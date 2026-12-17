"""Prior sampling and reconstruction grids (Gaussian prior p(z) = N(0, I))."""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image


@torch.no_grad()
def save_prior_samples(model, n: int, seed: int, path) -> Path:
    model.eval()
    imgs = model.sample(n, generator=torch.Generator().manual_seed(seed)).cpu()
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
    mu, _ = model.encode(x)
    rec = model.decode(mu)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_image(torch.cat([x, rec]).cpu(), path, nrow=n if n <= 8 else 8)
    return {"n": n, "mse_pixel_posterior_mean": ((rec - x) ** 2).mean().item(), "ids": list(batch["id"])}
