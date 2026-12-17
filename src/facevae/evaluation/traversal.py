"""Latent traversals: change one latent dimension, keep all others fixed, decode.

Row d of the grid: z = z0 with z[d] set to each value in `values`.
A traversal shows what the decoder does along one axis. It does not prove disentanglement.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torchvision.utils import save_image


def top_kl_dims(kl_per_dim, k: int) -> list[int]:
    kl = torch.as_tensor(kl_per_dim, dtype=torch.float64)
    return torch.argsort(kl, descending=True)[:k].tolist()


@torch.no_grad()
def latent_traversal(model, z0: torch.Tensor, dims: list[int], values: torch.Tensor):
    """Returns (zs [len(dims)*V, D], images [len(dims)*V, 3, 64, 64])."""
    device = next(model.parameters()).device
    rows = []
    for d in dims:
        z = z0.detach().to(device).repeat(len(values), 1)
        z[:, d] = values.to(device)
        rows.append(z)
    zs = torch.cat(rows)
    return zs, model.decode(zs)


@torch.no_grad()
def save_traversal(model, z0, dims, values, path) -> Path:
    model.eval()
    _, imgs = latent_traversal(model, z0, dims, values)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_image(imgs.cpu(), path, nrow=len(values))
    return Path(path)
