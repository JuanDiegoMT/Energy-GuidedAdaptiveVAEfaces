"""Fine-tune ONLY the decoder of a trained CVAE: pixel Gaussian NLL + w * perceptual distance.

The encoder is frozen, so q(z | x, y) does not change. Every prior fitted on that latent space (flow) stays
valid; `extra.latent_parent_sha256` records the checkpoint that defines the latent space.
w = 0 is the matched-steps control.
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
from torch.utils.data import DataLoader

from facevae.data.dataset import FaceDataset
from facevae.losses import gaussian_nll
from facevae.perceptual import PerceptualLoss, vgg16_features
from facevae.training.checkpoint import save_checkpoint
from facevae.training.ebm import file_sha256


@dataclass
class FinetuneConfig:
    cvae_checkpoint: str
    max_steps: int
    name: str = "decft"
    output_dir: str = "artifacts/runs"
    perceptual_weight: float = 0.0  # nats per unit of perceptual distance
    perceptual_batch: int = 32  # images per step that get the (slow) perceptual term
    perceptual_shift: bool = True
    batch_size: int = 64
    lr: float = 2e-4
    seed: int = 0
    log_every: int = 50


def joint_shift(x, xh, generator, m: int = 4):
    """Same random crop offset (0..m-1) for both images. It breaks the fixed alignment between the decoder's
    stride-2 grid and the VGG pooling grid, which otherwise lets checkerboard texture pass unpunished."""
    i, j = torch.randint(0, m, (2,), generator=generator).tolist()
    h, w = x.shape[2] - m + 1, x.shape[3] - m + 1
    return x[:, :, i:i + h, j:j + w], xh[:, :, i:i + h, j:j + w]


def finetune_decoder(cfg: FinetuneConfig, features=None) -> Path:
    from facevae.cli import _load_model
    if cfg.max_steps <= 0 or cfg.perceptual_weight < 0:
        raise ValueError("finetune needs max_steps > 0 and perceptual_weight >= 0")
    torch.manual_seed(cfg.seed)
    model, ck = _load_model(cfg.cvae_checkpoint)
    parent = ck["extra"].get("latent_parent_sha256") or file_sha256(cfg.cvae_checkpoint)
    for p in model.encoder.parameters():
        p.requires_grad_(False)
    model.decoder.train()
    perc = None
    if cfg.perceptual_weight > 0:
        perc = PerceptualLoss(features if features is not None else vgg16_features())
    data, sigma = ck["config"]["data"], ck["config"]["loss"]["obs_std"]
    ds = FaceDataset(data["manifest"], "train", data["attributes"], limit=data.get("train_limit"),
                     cache=data.get("cache_images", False), oversample=data.get("oversample") or {})
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(cfg.output_dir) / f"{cfg.name}-{stamp}-{uuid.uuid4().hex[:6]}"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"config": dataclasses.asdict(cfg), "latent_parent_sha256": parent}, indent=2))
    opt = torch.optim.Adam(model.decoder.parameters(), lr=cfg.lr)
    gen = torch.Generator().manual_seed(cfg.seed)
    shift_gen = torch.Generator().manual_seed(cfg.seed + 1)  # separate stream: same batches for every w
    step, t0 = 0, time.time()
    with (run / "metrics.jsonl").open("w") as log:
        while step < cfg.max_steps:
            for b in DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, generator=gen):
                x, y = b["image"], b["attributes"] if model.cond_dim else None
                with torch.no_grad():
                    mu, logvar = model.encode(x, y)
                    z = model.reparameterize(mu, logvar)
                xh = model.decode(z, y)
                nll = gaussian_nll(x, xh, sigma).mean()
                d = torch.zeros(())
                if perc is not None:
                    xp, xhp = x[:cfg.perceptual_batch], xh[:cfg.perceptual_batch]
                    if cfg.perceptual_shift:
                        xp, xhp = joint_shift(xp, xhp, shift_gen)
                    d = perc(xp, xhp).mean()
                loss = nll + cfg.perceptual_weight * d
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                step += 1
                if step % cfg.log_every == 0 or step == cfg.max_steps:
                    log.write(json.dumps({"step": step, "recon_nll": nll.item(), "perceptual": d.item(),
                                          "seconds": round(time.time() - t0, 1)}) + "\n")
                    log.flush()
                if step >= cfg.max_steps:
                    break
    save_checkpoint(run / "checkpoint.pt", model=model, optimizer=opt, config=ck["config"],
                    global_step=ck["global_step"] + step, epoch=0, batch_in_epoch=0,
                    manifest_sha256=ck["manifest_sha256"],
                    extra={"latent_parent_sha256": parent, "finetune": dataclasses.asdict(cfg)})
    return run
