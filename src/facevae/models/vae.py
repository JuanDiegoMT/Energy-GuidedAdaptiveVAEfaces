"""Baseline convolutional VAE for 64x64 RGB images in [0, 1].

Shapes (B = batch, D = latent_dim, c = channels):
  x [B,3,64,64] -> conv s2 x4 -> [B,c[-1],4,4] -> flatten -> linear -> mu, logvar [B,D]
  z [B,D] -> linear -> [B,c[-1],4,4] -> deconv s2 x4 -> logits [B,3,64,64] -> sigmoid -> x_mean
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

IMAGE_SHAPE = (3, 64, 64)
LOGVAR_MIN, LOGVAR_MAX = -30.0, 20.0  # numerical guard only; logged if hit (see docs)


@dataclass
class VAEOutput:
    x_mean: torch.Tensor  # decoder mean in [0,1], [B,3,64,64]
    mu: torch.Tensor  # [B,D]
    logvar: torch.Tensor  # [B,D]
    z: torch.Tensor  # [B,D]


class Encoder(nn.Module):
    def __init__(self, latent_dim: int, channels: tuple[int, ...]):
        super().__init__()
        if len(channels) != 4:
            raise ValueError("channels must have 4 entries (64 -> 4 needs 4 stride-2 convs)")
        layers, c_in = [], 3
        for c in channels:
            layers += [nn.Conv2d(c_in, c, 4, stride=2, padding=1), nn.LeakyReLU(0.2)]
            c_in = c
        self.conv = nn.Sequential(*layers)
        self.head = nn.Linear(channels[-1] * 4 * 4, 2 * latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(x).flatten(1)
        mu, logvar = self.head(h).chunk(2, dim=1)
        return mu, logvar.clamp(LOGVAR_MIN, LOGVAR_MAX)


class Decoder(nn.Module):
    def __init__(self, latent_dim: int, channels: tuple[int, ...]):
        super().__init__()
        rev = list(channels)[::-1]
        self.c0 = rev[0]
        self.fc = nn.Linear(latent_dim, rev[0] * 4 * 4)
        layers = []
        for c_in, c_out in zip(rev, rev[1:]):
            layers += [nn.ConvTranspose2d(c_in, c_out, 4, stride=2, padding=1), nn.LeakyReLU(0.2)]
        layers += [nn.ConvTranspose2d(rev[-1], 3, 4, stride=2, padding=1)]
        self.deconv = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.leaky_relu(self.fc(z), 0.2).view(-1, self.c0, 4, 4)
        return torch.sigmoid(self.deconv(h))


class VAE(nn.Module):
    def __init__(self, latent_dim: int = 64, channels: tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim, tuple(channels))
        self.decoder = Decoder(latent_dim, tuple(channels))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 4 or tuple(x.shape[1:]) != IMAGE_SHAPE:
            raise ValueError(f"expected input [B,3,64,64], got {list(x.shape)}")
        return self.encoder(x)

    @staticmethod
    def reparameterize(mu, logvar, eps: torch.Tensor | None = None, sample: bool = True):
        """z = mu + sigma * eps. sample=False returns mu (posterior mean)."""
        if not sample:
            return mu
        if eps is None:
            eps = torch.randn_like(mu)
        return mu + torch.exp(0.5 * logvar) * eps

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor, sample: bool = True, eps: torch.Tensor | None = None) -> VAEOutput:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar, eps=eps, sample=sample)
        return VAEOutput(x_mean=self.decode(z), mu=mu, logvar=logvar, z=z)

    @torch.no_grad()
    def sample(self, n: int, generator: torch.Generator | None = None, device=None) -> torch.Tensor:
        device = device or next(self.parameters()).device
        z = torch.randn(n, self.latent_dim, generator=generator).to(device)
        return self.decode(z)
