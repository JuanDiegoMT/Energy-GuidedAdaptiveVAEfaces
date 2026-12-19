"""Bounded VAE training loop with exact resume, diagnostics and non-finite checks."""
from __future__ import annotations

import json
import platform
import random
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from facevae.config import Config
from facevae.data.dataset import FaceDataset
from facevae.data.manifest import manifest_sha256
from facevae.evaluation.diagnostics import evaluate
from facevae.losses import vae_loss
from facevae.models.routing import balance_penalty, gate_entropy
from facevae.models.vae import VAE
from facevae.sampling.gaussian import save_prior_samples, save_reconstructions
from facevae.training.checkpoint import check_compatible, load_checkpoint, restore_rng, save_checkpoint


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("train.device=cuda but CUDA is not available")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def environment_info(device: torch.device) -> dict:
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                             cwd=Path(__file__).parent).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        rev = None
    return {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
            "device": str(device), "cuda": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "git_rev": rev}


def _grad_norm(module) -> float:
    sq = [p.grad.detach().pow(2).sum() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(sq).sum().sqrt()) if sq else 0.0


def _epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    g = torch.Generator().manual_seed(seed * 1_000_003 + epoch)
    return torch.randperm(n, generator=g).tolist()


def build_model(cfg: dict) -> VAE:
    """cfg = full resolved config dict (model + data.attributes)."""
    m = cfg["model"]
    cond_dim = len(cfg["data"]["attributes"]) if m.get("conditional") else 0
    dropout = m.get("dropout", 0.0)
    decoder = encoder = None
    if m.get("latent_grid"):
        from facevae.models.spatial import SpatialDecoder, SpatialEncoder
        encoder = SpatialEncoder(m["latent_dim"], m["channels"], m["latent_grid"], 3 + cond_dim)
        decoder = SpatialDecoder(m["latent_dim"], m["channels"], m["latent_grid"], cond_dim)
    if m.get("decoder", "plain") == "routed":
        from facevae.models.routing import RoutedDecoder
        w = m.get("expert_width", 1.0)
        decoder = RoutedDecoder(m["latent_dim"], [max(1, round(c * w)) for c in m["channels"]], cond_dim,
                                m.get("n_experts", 4), dropout, m.get("cond_every_layer", False))
    return VAE(latent_dim=m["latent_dim"], channels=tuple(m["channels"]), cond_dim=cond_dim, decoder=decoder,
               dropout=dropout, cond_every_layer=m.get("cond_every_layer", False), encoder=encoder)


def train(cfg: Config, resume=None) -> Path:
    device = resolve_device(cfg.train.device)
    cfgd = cfg.to_dict()
    mhash = manifest_sha256(cfg.data.manifest)
    train_ds = FaceDataset(cfg.data.manifest, "train", cfg.data.attributes, limit=cfg.data.train_limit,
                           cache=cfg.data.cache_images, oversample=cfg.data.oversample)
    val_ds = FaceDataset(cfg.data.manifest, "val", cfg.data.attributes, limit=cfg.data.val_limit,
                         cache=cfg.data.cache_images)
    if len(train_ds) == 0:
        raise ValueError("training split is empty")

    seed_everything(cfg.train.seed)
    model = build_model(cfgd).to(device)
    layout = torch.channels_last if cfg.model.latent_grid else torch.contiguous_format  # ≈ 20 % faster on CPU
    model = model.to(memory_format=layout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)
    step = epoch = bidx = 0
    if resume is not None:
        ck = load_checkpoint(resume)
        check_compatible(ck, cfgd, mhash)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step, epoch, bidx = ck["global_step"], ck["epoch"], ck["batch_in_epoch"]
        restore_rng(ck)
        run_dir = Path(resume).parent
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = Path(cfg.output_dir) / f"{cfg.name}-{stamp}-{uuid.uuid4().hex[:6]}"
        run_dir.mkdir(parents=True, exist_ok=False)

    meta_path = run_dir / "run.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"segments": []}
    meta.update({"config": cfgd, "manifest": str(cfg.data.manifest), "manifest_sha256": mhash,
                 "n_train": len(train_ds), "n_val": len(val_ds), "environment": environment_info(device)})
    meta["segments"].append({"start_step": step, "target_step": cfg.train.max_steps,
                             "resumed_from": str(resume) if resume else None,
                             "started": datetime.now(timezone.utc).isoformat()})
    meta_path.write_text(json.dumps(meta, indent=2))

    log = (run_dir / "metrics.jsonl").open("a", encoding="utf-8")
    bs, n = cfg.data.batch_size, len(train_ds)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, generator=torch.Generator())

    def checkpoint():
        save_checkpoint(run_dir / "checkpoint.pt", model=model, optimizer=opt, config=cfgd, global_step=step,
                        epoch=epoch, batch_in_epoch=bidx, manifest_sha256=mhash)

    def validate():
        if len(val_ds):
            v = evaluate(model, val_loader, cfg.loss.beta, cfg.loss.obs_std, device)
            log.write(json.dumps({"kind": "val", "step": step, **v}) + "\n")
            log.flush()

    model.train()
    t0 = time.time()
    while step < cfg.train.max_steps:
        order = _epoch_order(n, cfg.train.seed, epoch)[bidx * bs:]
        if not order:
            epoch, bidx = epoch + 1, 0
            continue
        loader = DataLoader(train_ds, batch_size=bs, sampler=order, num_workers=cfg.data.num_workers,
                            generator=torch.Generator())
        finished_epoch = True
        for batch in loader:
            x = batch["image"].to(device, memory_format=layout)
            y = None
            if model.cond_dim:
                if not batch["attr_mask"].all():
                    raise ValueError("conditional training needs every label; found missing labels")
                y = batch["attributes"].to(device)
            out = model(x, y)
            loss = vae_loss(x, out, cfg.loss.beta, cfg.loss.obs_std)
            gates = getattr(model.decoder, "last_gates", None)
            bal = balance_penalty(gates) if gates is not None else None
            if bal is not None and cfg.loss.balance_weight > 0:
                loss.total = loss.total + cfg.loss.balance_weight * bal
            if not torch.isfinite(loss.total):
                raise FloatingPointError(
                    f"non-finite loss at step {step}: recon={loss.recon_nll.item()} kl={loss.kl.item()} "
                    f"logvar[min,max]=[{out.logvar.min().item():.2f},{out.logvar.max().item():.2f}] "
                    f"|mu|max={out.mu.abs().max().item():.2f}")
            opt.zero_grad(set_to_none=True)
            loss.total.backward()
            gn_enc, gn_dec = _grad_norm(model.encoder), _grad_norm(model.decoder)
            if cfg.train.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            opt.step()
            step, bidx = step + 1, bidx + 1
            if step % cfg.train.log_every == 0 or step == cfg.train.max_steps:
                log.write(json.dumps({
                    "kind": "train", "step": step, "epoch": epoch, "loss": loss.total.item(),
                    "recon_nll": loss.recon_nll.item(), "kl": loss.kl.item(), "mse_pixel": loss.mse_pixel.item(),
                    "grad_norm_encoder": gn_enc, "grad_norm_decoder": gn_dec,
                    "logvar_min": out.logvar.min().item(), "logvar_max": out.logvar.max().item(),
                    "seconds": round(time.time() - t0, 2),
                    **({"gate_usage": gates.detach().mean(0).tolist(),
                        "gate_entropy": float(gate_entropy(gates.detach())),
                        "balance_penalty": float(bal.detach())} if gates is not None else {})}) + "\n")
                log.flush()
            if step % cfg.train.ckpt_every == 0:
                checkpoint()
                validate()
            if step >= cfg.train.max_steps:
                finished_epoch = False
                break
        if finished_epoch:
            epoch, bidx = epoch + 1, 0

    checkpoint()  # before validation: validation does not touch the global RNG anyway
    validate()
    log.close()
    save_prior_samples(model, 64, seed=0, path=run_dir / "samples.png")
    if len(val_ds):
        rec = save_reconstructions(model, val_ds, 8, run_dir / "reconstructions.png")
        (run_dir / "reconstructions.json").write_text(json.dumps(rec, indent=2))
    return run_dir
