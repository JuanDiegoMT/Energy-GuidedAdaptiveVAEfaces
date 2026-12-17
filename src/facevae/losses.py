"""VAE loss terms with explicit reductions.

Reduction rule (docs/decisions/0002-loss-reductions.md):
  * every term is first SUMMED over its own dimensions (pixels or latent dims)
    to give one value per example, shape [B];
  * the batch loss is the MEAN over examples.
So reconstruction and KL are on the same per-example scale (nats/example).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from facevae.models.vae import VAEOutput

_LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


def gaussian_nll(x: torch.Tensor, x_mean: torch.Tensor, obs_std: float) -> torch.Tensor:
    """-log N(x | x_mean, obs_std^2 I), summed over C,H,W. Returns [B].

    Equals SSE / (2 obs_std^2) + D * (log obs_std + 0.5 log 2pi).
    """
    if obs_std <= 0:
        raise ValueError("obs_std must be > 0")
    sq = ((x - x_mean) / obs_std) ** 2
    per_px = 0.5 * sq + math.log(obs_std) + _LOG_SQRT_2PI
    return per_px.flatten(1).sum(dim=1)


def kl_std_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(N(mu, diag exp(logvar)) || N(0, I)), summed over latent dims. Returns [B]."""
    return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).sum(dim=1)


def kl_per_dim(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL per latent dimension, averaged over the batch. Returns [D]."""
    return (0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)).mean(dim=0)


@dataclass
class LossOutput:
    total: torch.Tensor  # scalar: mean_i[recon_nll_i + beta * KL_i]
    recon_nll: torch.Tensor  # scalar: mean_i recon_nll_i (nats / example)
    kl: torch.Tensor  # scalar: mean_i KL_i (nats / example)
    mse_pixel: torch.Tensor  # scalar: mean squared error per pixel value (for reading only)


def vae_loss(x: torch.Tensor, out: VAEOutput, beta: float, obs_std: float) -> LossOutput:
    recon = gaussian_nll(x, out.x_mean, obs_std)
    kl = kl_std_normal(out.mu, out.logvar)
    total = (recon + beta * kl).mean()
    mse = ((x - out.x_mean) ** 2).mean().detach()
    return LossOutput(total=total, recon_nll=recon.mean(), kl=kl.mean(), mse_pixel=mse)
