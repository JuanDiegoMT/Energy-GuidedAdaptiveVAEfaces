"""Latent flow-matching prior for a frozen CVAE (idea from LSGM / latent diffusion / rectified flow).

Path: z_t = (1 - t) z_0 + t z_1, z_0 ~ N(0, I), z_1 ~ q(z | x, y) (aggregated train posterior).
Target velocity: z_1 - z_0. Sampling: Euler ODE from t = 0 to t = 1.
Classifier-free guidance: the net also learns v(z_t, t, null) (y dropped with prob p_uncond);
guided v = v_null + w (v_y - v_null). w = 1 means no guidance.
Shapes: z [B,D], t [B], y [B,K] or None -> v [B,D].
"""
from __future__ import annotations

import math

import torch
from torch import nn


def time_embedding(t: torch.Tensor, dim: int = 32) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, dtype=t.dtype) / half)
    a = t[:, None] * freqs[None] * 1000.0
    return torch.cat([a.sin(), a.cos()], dim=1)


class VelocityNet(nn.Module):
    def __init__(self, latent_dim: int, cond_dim: int = 0, hidden: int = 512, depth: int = 4, t_dim: int = 32):
        super().__init__()
        self.latent_dim, self.cond_dim, self.t_dim = latent_dim, cond_dim, t_dim
        # +1 input: "condition present" flag, so y = 0 and "no y" differ.
        d_in = latent_dim + t_dim + (cond_dim + 1 if cond_dim else 0)
        layers, d = [], d_in
        for _ in range(depth - 1):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, latent_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z, t, y=None, keep=None):
        """keep [B] in {0,1}: 0 drops y (unconditional branch). Default: keep y if given."""
        parts = [z, time_embedding(t, self.t_dim)]
        if self.cond_dim:
            if y is None:
                y, keep = torch.zeros(z.shape[0], self.cond_dim), torch.zeros(z.shape[0])
            elif keep is None:
                keep = torch.ones(z.shape[0])
            if y.shape != (z.shape[0], self.cond_dim):
                raise ValueError(f"flow condition y must be [{z.shape[0]},{self.cond_dim}]")
            parts += [y * keep[:, None], keep[:, None]]
        return self.net(torch.cat(parts, dim=1))


def make_field(latent_dim: int, cond_dim: int, hidden: int, depth: int, grid: int = 0,
               attn: bool = False, context: bool = False) -> nn.Module:
    """MLP for a vector latent (grid = 0), conv net for a spatial latent."""
    if not grid:
        if context:
            raise ValueError("a context image needs a spatial latent")
        return VelocityNet(latent_dim, cond_dim, hidden, depth)
    from facevae.models.spatial import SpatialVelocity
    return SpatialVelocity(latent_dim, cond_dim, hidden, depth, grid, attn=attn, context=context)


def shift_noise(n: torch.Tensor, shift: float) -> torch.Tensor:
    """Map uniform noise levels in [0, 1] toward 1 (pure noise), where the global layout is decided. shift = 1: no change."""
    return shift * n / (1 + (shift - 1) * n)


def flow_matching_loss(net, z1, y, p_uncond: float = 0.1, generator=None, shift: float = 1.0):
    b = z1.shape[0]
    z0 = torch.randn(z1.shape, generator=generator)
    t = torch.rand(b, generator=generator)
    if shift != 1.0:
        t = 1 - shift_noise(1 - t, shift)
    zt = (1 - t[:, None]) * z0 + t[:, None] * z1
    keep = (torch.rand(b, generator=generator) >= p_uncond).float() if y is not None else None
    v = net(zt, t, y, keep)
    return (v - (z1 - z0)).pow(2).sum(1).mean()


@torch.no_grad()
def sample_flow(net, z0, y=None, steps: int = 100, guidance: float = 1.0):
    """Euler ODE, deterministic given z0. Batched in chunks of 1000 to bound RAM."""
    out = []
    for i in range(0, len(z0), 1000):
        z = z0[i:i + 1000].clone()
        yy = None if y is None else y[i:i + 1000]
        for k in range(steps):
            t = torch.full((z.shape[0],), k / steps)
            v = net(z, t, yy)
            if yy is not None and guidance != 1.0:
                v_null = net(z, t, yy, torch.zeros(z.shape[0]))
                v = v_null + guidance * (v - v_null)
            z = z + v / steps
        out.append(z)
    return torch.cat(out)


class EMA:
    """Exponential moving average of parameters (used by diffusion / flow models for sampling)."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
