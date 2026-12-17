"""Stage 4: fit a latent energy correction to a FROZEN CVAE's aggregated training posterior.

Positives: z ~ q(z | x, y) for training images (cached once, with provenance).
Negatives: short-run ULA chains on U(z, y) = 0.5||z||^2 + E(z, y), started at N(0, I),
           with the SAME y as the positives (matched conditioning).
Loss (contrastive approximation of the likelihood gradient):
  L = mean E(z_pos, y) - mean E(z_neg.detach(), y) + reg * mean(E_pos^2 + E_neg^2)
The reg term keeps energies near 0 (stops runaway magnitudes). No gradient through chains.
No replay buffer (short-run, noise-initialised chains).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from facevae.models.energy import EnergyNet, total_potential
from facevae.sampling.langevin import langevin


@dataclass
class EBMConfig:
    name: str = "ebm"
    output_dir: str = "artifacts/runs"
    cvae_checkpoint: str = ""
    hidden: int = 256
    max_steps: int = 0
    batch_size: int = 256
    lr: float = 1e-4
    langevin_steps: int = 30
    step_size: float = 0.01
    reg: float = 0.1
    seed: int = 0
    log_every: int = 50
    posterior_draws: int = 1  # z samples per training image in the cache
    train_limit: int | None = None


def load_ebm_config(path, overrides: dict | None = None) -> EBMConfig:
    raw = yaml.safe_load(Path(path).read_text()) if path else {}
    raw = {**(raw or {}), **(overrides or {})}
    unknown = set(raw) - {f.name for f in dataclasses.fields(EBMConfig)}
    if unknown:
        raise ValueError(f"unknown ebm config keys: {sorted(unknown)}")
    cfg = EBMConfig(**raw)
    if cfg.max_steps <= 0 or not cfg.cvae_checkpoint:
        raise ValueError("ebm needs max_steps > 0 and cvae_checkpoint")
    return cfg


def ebm_loss(energy, z_pos, z_neg, y, reg: float) -> dict:
    e_pos, e_neg = energy(z_pos, y), energy(z_neg.detach(), y)
    cd = e_pos.mean() - e_neg.mean()
    loss = cd + reg * (e_pos.pow(2).mean() + e_neg.pow(2).mean())
    return {"loss": loss, "cd": cd.detach(), "e_pos": e_pos.mean().detach(), "e_neg": e_neg.mean().detach()}


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.no_grad()
def cache_posterior(model, dataset, draws: int, seed: int, batch_size: int = 256) -> dict:
    """z ~ q(z|x,y) for every image (draws per image). Returns {"z": [N*draws,D], "y": [N*draws,K]}."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    zs, ys = [], []
    for b in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        y = b["attributes"]
        mu, logvar = model.encode(b["image"], y)
        for _ in range(draws):
            zs.append(mu + torch.exp(0.5 * logvar) * torch.randn(mu.shape, generator=g))
            ys.append(y)
    return {"z": torch.cat(zs), "y": torch.cat(ys)}


def train_ebm(cfg: EBMConfig) -> Path:
    from facevae.cli import _load_model
    from facevae.data.dataset import FaceDataset
    torch.manual_seed(cfg.seed)
    model, ck = _load_model(cfg.cvae_checkpoint)
    if not model.cond_dim:
        raise ValueError("Stage 4 needs a conditional (CVAE) checkpoint")
    for p in model.parameters():
        p.requires_grad_(False)
    data = ck["config"]["data"]
    ds = FaceDataset(data["manifest"], "train", data["attributes"], limit=cfg.train_limit,
                     cache=data.get("cache_images", False))
    t0 = time.time()
    cache = cache_posterior(model, ds, cfg.posterior_draws, cfg.seed)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(cfg.output_dir) / f"{cfg.name}-{stamp}-{uuid.uuid4().hex[:6]}"
    run.mkdir(parents=True)
    ck_sha = file_sha256(cfg.cvae_checkpoint)
    prov = {"cvae_checkpoint": str(cfg.cvae_checkpoint), "cvae_sha256": ck_sha,
            "manifest_sha256": ck["manifest_sha256"], "n": int(cache["z"].shape[0]), "split": "train",
            "seconds": round(time.time() - t0, 1)}
    torch.save({**cache, "provenance": prov}, run / "latent_cache.pt")
    energy = EnergyNet(model.latent_dim, model.cond_dim, cfg.hidden)
    opt = torch.optim.Adam(energy.parameters(), lr=cfg.lr, betas=(0.0, 0.999))
    g = torch.Generator().manual_seed(cfg.seed + 1)
    n = cache["z"].shape[0]
    log = (run / "metrics.jsonl").open("w")
    for step in range(1, cfg.max_steps + 1):
        idx = torch.randint(0, n, (cfg.batch_size,), generator=g)
        z_pos, y = cache["z"][idx], cache["y"][idx]
        z0 = torch.randn(z_pos.shape, generator=g)
        z_neg, diag = langevin(lambda z, yy: total_potential(energy, z, yy), z0, y, cfg.langevin_steps,
                               cfg.step_size, generator=g, record=step % cfg.log_every == 0)
        out = ebm_loss(energy, z_pos, z_neg, y, cfg.reg)
        if not torch.isfinite(out["loss"]):
            raise FloatingPointError(f"non-finite EBM loss at step {step}")
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        gn = float(torch.stack([p.grad.norm() for p in energy.parameters()]).norm())
        opt.step()
        if step % cfg.log_every == 0 or step == cfg.max_steps:
            log.write(json.dumps({"step": step, **{k: float(v.detach()) for k, v in out.items()}, "param_grad_norm": gn,
                                  "z_pos_norm": z_pos.norm(dim=1).mean().item(),
                                  "z_neg_norm": z_neg.norm(dim=1).mean().item(),
                                  "chain_last_grad_norm": diag["grad_norm"][-1] if diag["grad_norm"] else None,
                                  "seconds": round(time.time() - t0, 1)}) + "\n")
            log.flush()
    log.close()
    torch.save({"energy": energy.state_dict(), "config": dataclasses.asdict(cfg), "latent_dim": model.latent_dim,
                "cond_dim": model.cond_dim, "cvae_sha256": ck_sha, "provenance": prov}, run / "energy.pt")
    (run / "run.json").write_text(json.dumps({"config": dataclasses.asdict(cfg), "provenance": prov}, indent=2))
    return run


def load_energy(path) -> tuple[EnergyNet, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    e = EnergyNet(ck["latent_dim"], ck["cond_dim"], ck["config"]["hidden"])
    e.load_state_dict(ck["energy"])
    for p in e.parameters():
        p.requires_grad_(False)
    return e.eval(), ck
