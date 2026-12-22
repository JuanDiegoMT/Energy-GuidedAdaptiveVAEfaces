"""NCP-style energy corrector (Aneja et al., 2021, "A contrastive learning approach for training VAE priors").

A critic D tells real spatial latents (q(z|x), with the coarse image of the real face) from prior samples (with
their generated coarse image). With balanced classes, D/(1-D) = exp(logit) estimates p_real / p_prior, so the
energy E = -logit corrects the prior: p_corrected ∝ p_prior · exp(-E). Sampling uses SIR over K candidates.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from facevae.models.spatial import _maps, grid_channels


class LatentCritic(nn.Module):
    """Energy of a spatial latent given the coarse image (pooled to the latent grid) and the labels."""

    def __init__(self, latent_dim: int, grid: int, cond_dim: int = 0, width: int = 64):
        super().__init__()
        self.latent_dim, self.grid, self.zc = latent_dim, grid, grid_channels(latent_dim, grid)
        w, a = width, nn.SiLU()
        self.net = nn.Sequential(
            nn.Conv2d(self.zc + 3 + cond_dim, w, 3, padding=1), a,
            nn.Conv2d(w, w, 3, padding=1), a,
            nn.Conv2d(w, 2 * w, 4, 2, 1), a,  # grid / 2
            nn.Conv2d(2 * w, 2 * w, 4, 2, 1), a,  # grid / 4
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2 * w, 1))

    def forward(self, z, ctx, y=None):
        h = [z.view(-1, self.zc, self.grid, self.grid), F.adaptive_avg_pool2d(ctx, self.grid)]
        if y is not None:
            h.append(_maps(y, self.grid))
        return -self.net(torch.cat(h, 1)).squeeze(1)  # energy = -logit


def sir_select(energy: torch.Tensor, generator=None) -> torch.Tensor:
    """energy [K, n] (K candidates per row) -> index [n] of the kept candidate, drawn with weights exp(-E)."""
    p = torch.softmax(-energy, dim=0).T
    return torch.multinomial(p, 1, generator=generator).squeeze(1)


def effective_sample_size(energy: torch.Tensor) -> torch.Tensor:
    """Mean over rows of 1 / sum(w^2), w = normalized SIR weights: 1 = one candidate dominates, K = uniform."""
    w = torch.softmax(-energy, dim=0)
    return (1 / (w ** 2).sum(0)).mean()
