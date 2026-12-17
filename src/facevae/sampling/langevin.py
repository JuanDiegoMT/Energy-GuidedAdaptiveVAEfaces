"""Unadjusted Langevin algorithm (ULA) at temperature 1.

z_{t+1} = z_t - h * grad_z U(z_t, y) + sqrt(2h) * eps,  eps ~ N(0, I)
Finite h and finite steps give biased samples (no Metropolis correction).
Each step recreates z as a fresh leaf, so the autograd graph never grows across steps.
Parameter gradients are not accumulated (torch.autograd.grad w.r.t. z only).
"""
from __future__ import annotations

import math

import torch


def langevin(potential, z0: torch.Tensor, y, steps: int, step_size: float,
             generator: torch.Generator | None = None, record: bool = True):
    """potential(z, y) -> [B]. Returns (z [B,D] detached, diagnostics dict of per-step means)."""
    if steps < 0 or step_size <= 0:
        raise ValueError("steps must be >= 0 and step_size > 0")
    z = z0.detach().clone()
    diag = {"potential": [], "grad_norm": [], "z_norm": []}
    noise_scale = math.sqrt(2 * step_size)
    for _ in range(steps):
        z = z.detach().requires_grad_(True)
        with torch.enable_grad():
            u = potential(z, y)
            (g,) = torch.autograd.grad(u.sum(), z)
        noise = torch.randn(z.shape, generator=generator).to(z.device)
        z = (z - step_size * g + noise_scale * noise).detach()
        if record:
            diag["potential"].append(u.detach().mean().item())
            diag["grad_norm"].append(g.norm(dim=1).mean().item())
            diag["z_norm"].append(z.norm(dim=1).mean().item())
        if not torch.isfinite(z).all():
            raise FloatingPointError(f"non-finite latent in Langevin step {len(diag['potential'])}")
    return z.detach(), diag
