"""Prior sampling and reconstruction grids (Gaussian prior p(z) = N(0, I))."""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image


def all_conditions(k: int) -> torch.Tensor:
    """All 2^k binary condition vectors [2^k, k]; row i = binary digits of i (attribute 0 = lowest bit)."""
    i = torch.arange(2 ** k)
    return ((i[:, None] >> torch.arange(k)) & 1).float()


@torch.no_grad()
def condition_sweep(model, z: torch.Tensor, attr_index: int, base_y: torch.Tensor | None = None):
    """Fixed z, attribute `attr_index` set to 0 then 1; others from base_y (default 0).
    Returns (ys [2B,K], images [2B,3,64,64]). Rows 0..B-1: attr=0, rows B..2B-1: attr=1."""
    b = z.shape[0]
    base = torch.zeros(b, model.cond_dim) if base_y is None else base_y.clone().float()
    y0, y1 = base.clone(), base.clone()
    y0[:, attr_index], y1[:, attr_index] = 0.0, 1.0
    ys, zz = torch.cat([y0, y1]), torch.cat([z, z])
    device = next(model.parameters()).device
    return ys, model.decode(zz.to(device), ys.to(device))


@torch.no_grad()
def save_prior_samples(model, n: int, seed: int, path) -> Path:
    """Conditional models: rows cycle through all 2^K condition vectors."""
    model.eval()
    y = None
    if getattr(model, "cond_dim", 0):
        combos = all_conditions(model.cond_dim)
        y = combos[torch.arange(n) % len(combos)]
    imgs = model.sample(n, y=y, generator=torch.Generator().manual_seed(seed)).cpu()
    if not torch.isfinite(imgs).all():
        raise FloatingPointError("non-finite sample values")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_image(imgs, path, nrow=8)
    return Path(path)


@torch.no_grad()
def save_reconstructions(model, dataset, n: int, path) -> dict:
    """Top rows: originals. Bottom rows: posterior-mean reconstructions decode(mu)."""
    model.eval()
    device = next(model.parameters()).device
    n = min(n, len(dataset))
    if n == 0:
        raise ValueError("dataset split is empty")
    batch = next(iter(DataLoader(dataset, batch_size=n, shuffle=False, generator=torch.Generator())))
    x = batch["image"].to(device)
    y = batch["attributes"].to(device) if getattr(model, "cond_dim", 0) else None
    mu, _ = model.encode(x, y)
    rec = model.decode(mu, y)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_image(torch.cat([x, rec]).cpu(), path, nrow=n if n <= 8 else 8)
    return {"n": n, "mse_pixel_posterior_mean": ((rec - x) ** 2).mean().item(), "ids": list(batch["id"])}
