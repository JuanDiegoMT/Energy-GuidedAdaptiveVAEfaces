"""Train the NCP critic of the detail level (see facevae.models.ncp).

Positives: z ~ q(z|x,y) of the spatial CVAE for every training face, with the coarse image decoded from the
vector CVAE posterior (the same pairs the detail EBM was trained on). Negatives: samples of the full two-level
prior (coarse image from the level-1 EBM, spatial latent from the detail EBM). Batches are half and half.
The last `heldout` fraction of each set is not trained on; the state with the lowest held-out loss is kept.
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
import torch.nn.functional as F

from facevae.models.ncp import LatentCritic


@dataclass
class NCPConfig:
    spatial_checkpoint: str
    base_checkpoint: str
    base_prior: str
    fine_prior: str
    n_negatives: int = 10000
    steps: int = 3000
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    width: int = 64
    flow_steps: int = 50
    guidance: float = 2.0
    base_guidance: float = 3.0
    heldout: float = 0.1
    seed: int = 0
    log_every: int = 100
    name: str = "ncp"
    output_dir: str = "artifacts/runs"


@torch.no_grad()
def _positives(model, base, ds, grid, seed):
    from facevae.training.ebm import cache_posterior
    z = cache_posterior(model, ds, 1, seed)
    zb = cache_posterior(base, ds, 1, seed + 7)["z"]
    ctx = torch.cat([F.avg_pool2d(base.decode(zb[i:i + 256], z["y"][i:i + 256]), 64 // grid)
                     for i in range(0, len(zb), 256)])
    return z["z"], ctx, z["y"]


def _split(n, frac):
    k = max(1, int(round(n * frac)))
    return slice(0, n - k), slice(n - k, n)


def train_ncp(cfg: NCPConfig) -> Path:
    from facevae.cli import _load_model
    from facevae.data.dataset import FaceDataset
    from facevae.evaluation.protocol import cascade_prior, check_flow_matches
    from facevae.training.ebm import file_sha256
    from facevae.training.multiscale_ebm import load_multiscale
    torch.manual_seed(cfg.seed)
    t0 = time.time()
    model, ck = _load_model(cfg.spatial_checkpoint)
    base, _ = _load_model(cfg.base_checkpoint)
    _, fmeta = load_multiscale(cfg.fine_prior)
    check_flow_matches({"cvae_sha256": fmeta["cvae_sha256"]}, cfg.spatial_checkpoint, ck)
    grid = ck["config"]["model"]["latent_grid"]
    data = ck["config"]["data"]
    ds = FaceDataset(data["manifest"], "train", data["attributes"])
    zp, cp, yp = _positives(model, base, ds, grid, cfg.seed)
    del ds
    prior = cascade_prior(cfg.fine_prior, cfg.base_checkpoint, cfg.base_prior, cfg.flow_steps, cfg.guidance,
                          cfg.base_guidance, cfg.seed + 303)
    g = torch.Generator().manual_seed(cfg.seed + 1)
    yn = yp[torch.randint(0, len(yp), (cfg.n_negatives,), generator=g)]  # same label distribution as the positives
    zn = prior(torch.randn(cfg.n_negatives, model.latent_dim, generator=g), yn)
    cn = F.avg_pool2d(prior.coarse, 64 // grid)
    del prior
    t_data = time.time() - t0
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(cfg.output_dir) / f"{cfg.name}-{stamp}-{uuid.uuid4().hex[:6]}"
    run.mkdir(parents=True)
    critic = LatentCritic(model.latent_dim, grid, model.cond_dim, cfg.width)
    opt = torch.optim.AdamW(critic.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps)
    (tp, hp), (tn, hn) = _split(len(zp), cfg.heldout), _split(len(zn), cfg.heldout)
    sets = {"train": ((zp[tp], cp[tp], yp[tp]), (zn[tn], cn[tn], yn[tn])),
            "heldout": ((zp[hp], cp[hp], yp[hp]), (zn[hn], cn[hn], yn[hn]))}

    def batch(pos, neg, idx_p, idx_n):
        z, c, y = (torch.cat([pos[i][idx_p], neg[i][idx_n]]) for i in range(3))
        return z, c, y, torch.cat([torch.ones(len(idx_p)), torch.zeros(len(idx_n))])

    @torch.no_grad()
    def heldout():
        pos, neg = sets["heldout"]
        z, c, y, t = batch(pos, neg, torch.arange(len(pos[0])), torch.arange(len(neg[0])))
        logit = -critic.eval()(z, c, y)
        critic.train()
        w = torch.where(t > 0, 0.5 / len(pos[0]), 0.5 / len(neg[0]))  # balanced classes
        loss = (w * F.binary_cross_entropy_with_logits(logit, t, reduction="none")).sum()
        acc = 0.5 * ((logit[t > 0] > 0).float().mean() + (logit[t == 0] < 0).float().mean())
        return loss.item(), acc.item()

    best, best_state = float("inf"), None
    log = (run / "metrics.jsonl").open("w")
    half = cfg.batch_size // 2
    pos, neg = sets["train"]
    for step in range(1, cfg.steps + 1):
        ip = torch.randint(0, len(pos[0]), (half,), generator=g)
        i_n = torch.randint(0, len(neg[0]), (half,), generator=g)
        z, c, y, t = batch(pos, neg, ip, i_n)
        loss = F.binary_cross_entropy_with_logits(-critic(z, c, y), t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % cfg.log_every == 0 or step == cfg.steps:
            h_loss, h_acc = heldout()
            if h_loss < best:
                best, best_state = h_loss, {k: v.clone() for k, v in critic.state_dict().items()}
            log.write(json.dumps({"step": step, "train_loss": loss.item(), "heldout_loss": h_loss,
                                  "heldout_acc": h_acc, "seconds": time.time() - t0}) + "\n")
            log.flush()
    torch.save({"critic": best_state, "latent_dim": model.latent_dim, "grid": grid, "cond_dim": model.cond_dim,
                "width": cfg.width, "config": dataclasses.asdict(cfg), "cvae_sha256": fmeta["cvae_sha256"],
                "base_sha256": file_sha256(cfg.base_checkpoint), "fine_prior_sha256": file_sha256(cfg.fine_prior),
                "n_positives": len(zp), "n_negatives": len(zn), "best_heldout_loss": best,
                "seconds_data": t_data}, run / "critic.pt")
    return run


def load_critic(path) -> tuple[LatentCritic, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    critic = LatentCritic(ck["latent_dim"], ck["grid"], ck["cond_dim"], ck["width"])
    critic.load_state_dict(ck["critic"])
    for p in critic.parameters():
        p.requires_grad_(False)
    return critic.eval(), ck
