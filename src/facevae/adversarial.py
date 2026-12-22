"""Adversarial loss for the decoder, as in the VQGAN / Latent Diffusion autoencoder (Esser et al., 2021).

PatchGAN discriminator: a small conv net that scores every overlapping patch (about 22 x 22 pixels here), so it
judges local texture and sharpness, not the whole face. Hinge loss. The adversarial weight of the decoder is set
every step from gradient norms at the last decoder layer: lambda = |grad rec| / |grad adv|, so neither term dominates.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class PatchDiscriminator(nn.Module):
    """[B,3,64,64] in [0,1] -> [B,1,h,w] patch scores (no sigmoid). Spectral norm keeps it smooth on CPU-small batches."""

    def __init__(self, width: int = 64):
        super().__init__()
        sn = nn.utils.parametrizations.spectral_norm
        c = [3, width, 2 * width, 4 * width]
        layers = []
        for i in range(3):
            layers += [sn(nn.Conv2d(c[i], c[i + 1], 4, stride=2 if i < 2 else 1, padding=1)), nn.LeakyReLU(0.2)]
        self.net = nn.Sequential(*layers, sn(nn.Conv2d(c[-1], 1, 4, padding=1)))

    def forward(self, x):
        return self.net(2 * x - 1)


def hinge_d_loss(real_scores: torch.Tensor, fake_scores: torch.Tensor) -> torch.Tensor:
    return 0.5 * (F.relu(1 - real_scores).mean() + F.relu(1 + fake_scores).mean())


def adaptive_weight(rec_loss, adv_loss, last_layer, max_weight: float = 1e4):
    """|d rec / d W| / |d adv / d W| at the last decoder weight W (VQGAN); a number, no gradient."""
    g_rec = torch.autograd.grad(rec_loss, last_layer, retain_graph=True)[0]
    g_adv = torch.autograd.grad(adv_loss, last_layer, retain_graph=True)[0]
    return (g_rec.norm() / (g_adv.norm() + 1e-4)).clamp(0, max_weight).detach()
