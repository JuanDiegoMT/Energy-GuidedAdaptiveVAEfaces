"""Train a latent flow-matching prior on a FROZEN CVAE (alternative to the Stage 4 EBM).

Positives come from the same cached posterior as the EBM (latent_cache.pt) when `latent_cache` is set,
so EBM and flow see identical data. The cache provenance must match the CVAE checkpoint hash.
"""
from __future__ import annotations

import dataclasses
import json
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from facevae.models.flow import EMA, flow_matching_loss, make_field
from facevae.training.ebm import cache_posterior, file_sha256


@dataclass
class FlowConfig:
    name: str = "flow"
    kind: str = "velocity"  # velocity (flow matching) | energy (multi-scale EBM)
    output_dir: str = "artifacts/runs"
    cvae_checkpoint: str = ""
    base_checkpoint: str = ""  # two-level model: vector CVAE whose decoded image conditions a spatial latent
    latent_cache: str = ""  # optional: <ebm run>/latent_cache.pt
    hidden: int = 512
    depth: int = 4
    attention: bool = False  # spatial latent only: self-attention after every block
    noise_shift: float = 1.0  # > 1: train more on high noise levels (global layout)
    max_steps: int = 0
    batch_size: int = 512
    lr: float = 1e-3
    p_uncond: float = 0.1
    ema_decay: float = 0.999
    seed: int = 0
    log_every: int = 500
    ckpt_every: int = 0  # > 0: write <run>/resume.pt every N steps
    resume: str = ""  # path of a resume.pt: continue that run in its own folder
    posterior_draws: int = 1
    train_limit: int | None = None


def load_flow_config(path, overrides: dict | None = None) -> FlowConfig:
    raw = yaml.safe_load(Path(path).read_text()) if path else {}
    raw = {**(raw or {}), **(overrides or {})}
    unknown = set(raw) - {f.name for f in dataclasses.fields(FlowConfig)}
    if unknown:
        raise ValueError(f"unknown flow config keys: {sorted(unknown)}")
    cfg = FlowConfig(**raw)
    if cfg.max_steps <= 0 or not cfg.cvae_checkpoint:
        raise ValueError("flow needs max_steps > 0 and cvae_checkpoint")
    if cfg.kind not in ("velocity", "energy"):
        raise ValueError(f"unknown kind {cfg.kind}")
    return cfg


def train_flow(cfg: FlowConfig) -> Path:
    from facevae.cli import _load_model
    torch.manual_seed(cfg.seed)
    model, ck = _load_model(cfg.cvae_checkpoint)
    ck_sha = file_sha256(cfg.cvae_checkpoint)
    t0 = time.time()
    if cfg.latent_cache:
        cache = torch.load(cfg.latent_cache, map_location="cpu", weights_only=True)
        if cache["provenance"]["cvae_sha256"] != ck_sha:
            raise ValueError("latent cache belongs to another checkpoint")
    else:
        from facevae.data.dataset import FaceDataset
        data = ck["config"]["data"]
        ds = FaceDataset(data["manifest"], "train", data["attributes"], limit=cfg.train_limit,
                         cache=data.get("cache_images", False))
        cache = cache_posterior(model, ds, cfg.posterior_draws, cfg.seed)
        del ds  # free the image cache
    base, base_sha = None, None
    if cfg.base_checkpoint:
        from facevae.data.dataset import FaceDataset
        if cfg.latent_cache:
            raise ValueError("base_checkpoint needs fresh latents; leave latent_cache empty")
        base, bck = _load_model(cfg.base_checkpoint)
        if bck["config"]["data"]["attributes"] != ck["config"]["data"]["attributes"]:
            raise ValueError("base and spatial CVAE need the same attributes")
        data, base_sha = ck["config"]["data"], file_sha256(cfg.base_checkpoint)
        ds = FaceDataset(data["manifest"], "train", data["attributes"], limit=cfg.train_limit,
                         cache=data.get("cache_images", False))
        z_base = cache_posterior(base, ds, cfg.posterior_draws, cfg.seed + 7)["z"]  # same row order as cache["z"]
        del ds
    z_all, y_all = cache["z"], (cache["y"] if model.cond_dim else None)
    state = None
    if cfg.resume:
        state = torch.load(cfg.resume, map_location="cpu", weights_only=True)
        skip = ("resume", "ckpt_every", "output_dir")
        new, old = dataclasses.asdict(cfg), state["config"]
        diff = [k for k in new if k not in skip and new[k] != old.get(k)]
        if diff or state["cvae_sha256"] != ck_sha or state["base_sha256"] != base_sha:
            raise ValueError(f"cannot resume: different config or checkpoints {diff}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(cfg.output_dir) / f"{cfg.name}-{stamp}-{uuid.uuid4().hex[:6]}"
    if state:
        run = Path(cfg.resume).parent
    else:
        run.mkdir(parents=True)
    if cfg.kind == "energy":
        from facevae.models.multiscale_energy import MultiscaleEnergy, denoising_loss
        net_cls, loss_fn = MultiscaleEnergy, denoising_loss
    else:
        net_cls, loss_fn = make_field, flow_matching_loss
    grid = ck["config"]["model"].get("latent_grid", 0)
    net = net_cls(model.latent_dim, model.cond_dim, cfg.hidden, cfg.depth, grid, cfg.attention,
                  base is not None)
    ema = EMA(net, cfg.ema_decay)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.max_steps)
    g = torch.Generator().manual_seed(cfg.seed + 1)
    n = z_all.shape[0]
    run_loss, first = 0.0, 1
    if state:
        net.load_state_dict(state["net"])
        ema.shadow = state["ema"]
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        g.set_state(state["generator"])
        run_loss, first = state["run_loss"], state["step"] + 1
    log = (run / "metrics.jsonl").open("a")
    for step in range(first, cfg.max_steps + 1):
        idx = torch.randint(0, n, (cfg.batch_size,), generator=g)
        field = net
        if base is not None:
            from facevae.models.multiscale_energy import WithContext
            with torch.no_grad():
                field = WithContext(net, base.decode(z_base[idx], y_all[idx]))
        loss = loss_fn(field, z_all[idx], None if y_all is None else y_all[idx], cfg.p_uncond, g,
                       cfg.noise_shift)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite flow loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        ema.update(net)
        run_loss += loss.item() if not loss.requires_grad else float(loss.detach())
        if step % cfg.log_every == 0 or step == cfg.max_steps:
            k = step % cfg.log_every or cfg.log_every
            log.write(json.dumps({"step": step, "loss": run_loss / k, "lr": sched.get_last_lr()[0],
                                  "seconds": round(time.time() - t0, 1)}) + "\n")
            log.flush()
            run_loss = 0.0
        if cfg.ckpt_every and step % cfg.ckpt_every == 0 and step < cfg.max_steps:
            torch.save({"step": step, "net": net.state_dict(), "ema": ema.shadow, "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "generator": g.get_state(), "run_loss": run_loss,
                        "config": dataclasses.asdict(cfg), "cvae_sha256": ck_sha, "base_sha256": base_sha}, run / "resume.tmp")
            (run / "resume.tmp").replace(run / "resume.pt")  # atomic: a power cut leaves the previous file
    log.close()
    prov = {"cvae_checkpoint": str(cfg.cvae_checkpoint), "cvae_sha256": ck_sha, "n": n,
            "latent_cache": cfg.latent_cache or None}
    torch.save({"velocity": ema.shadow, "velocity_raw": net.state_dict(), "config": dataclasses.asdict(cfg),
                "latent_dim": model.latent_dim, "cond_dim": model.cond_dim, "latent_grid": grid, "base_sha256": base_sha, "cvae_sha256": ck_sha}, run / "flow.pt")
    (run / "run.json").write_text(json.dumps({"config": dataclasses.asdict(cfg), "provenance": prov}, indent=2))
    (run / "resume.pt").unlink(missing_ok=True)
    return run


def load_flow(path, ema: bool = True) -> tuple[torch.nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["config"].get("kind", "velocity") != "velocity":
        raise ValueError("this file holds an energy, not a velocity net")
    net = make_field(ck["latent_dim"], ck["cond_dim"], ck["config"]["hidden"], ck["config"]["depth"],
                     ck.get("latent_grid", 0), ck["config"].get("attention", False),
                     bool(ck["config"].get("base_checkpoint")))
    net.load_state_dict(ck["velocity"] if ema else ck["velocity_raw"])
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval(), ck
