"""Baseline convolutional VAE for 64x64 RGB images in [0, 1].

Shapes (B = batch, D = latent_dim, c = channels):
  x [B,3,64,64] -> conv s2 x4 -> [B,c[-1],4,4] -> flatten -> linear -> mu, logvar [B,D]
  z [B,D] -> linear -> [B,c[-1],4,4] -> deconv s2 x4 -> logits [B,3,64,64] -> sigmoid -> x_mean

Conditional mode (CVAE, cond_dim = K > 0), y [B,K] multi-label in {0,1}:
  encoder input  = concat(x, y broadcast to K constant channels) -> [B,3+K,64,64]  (q(z|x,y))
  decoder input  = concat(z, y) -> [B,D+K]                                          (p(x|z,y))
Prior stays N(0, I).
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
    def __init__(self, latent_dim: int, channels: tuple[int, ...], in_ch: int = 3):
        super().__init__()
        if len(channels) != 4:
            raise ValueError("channels must have 4 entries (64 -> 4 needs 4 stride-2 convs)")
        layers, c_in = [], in_ch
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
    """cond_every_layer=True: y [B,K] is also concatenated as K constant channels to the input of EVERY
    transposed-conv block (stronger conditioning; the plain CVAE only feeds y to the first linear layer)."""

    def __init__(self, latent_dim: int, channels: tuple[int, ...], cond_dim: int = 0, dropout: float = 0.0,
                 cond_every_layer: bool = False):
        super().__init__()
        if cond_every_layer and cond_dim == 0:
            raise ValueError("cond_every_layer needs cond_dim > 0")
        rev = list(channels)[::-1]
        self.c0 = rev[0]
        self.cond_dim = cond_dim
        self.cond_every_layer = cond_every_layer
        extra = cond_dim if cond_every_layer else 0
        self.fc = nn.Linear(latent_dim + cond_dim, rev[0] * 4 * 4)
        layers = []
        for c_in, c_out in zip(rev, rev[1:]):
            layers += [nn.ConvTranspose2d(c_in + extra, c_out, 4, stride=2, padding=1), nn.LeakyReLU(0.2)]
            if dropout > 0:  # Stage 5C MC dropout; absent when 0 so old checkpoints keep their keys
                layers += [nn.Dropout(dropout)]
        layers += [nn.ConvTranspose2d(rev[-1] + extra, 3, 4, stride=2, padding=1)]
        self.deconv = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.leaky_relu(self.fc(z), 0.2).view(-1, self.c0, 4, 4)
        if not self.cond_every_layer:
            return torch.sigmoid(self.deconv(h))
        y = z[:, -self.cond_dim:]
        for layer in self.deconv:
            if isinstance(layer, nn.ConvTranspose2d):
                h = torch.cat([h, y[:, :, None, None].expand(-1, -1, *h.shape[2:])], dim=1)
            h = layer(h)
        return torch.sigmoid(h)


class VAE(nn.Module):
    def __init__(self, latent_dim: int = 64, channels: tuple[int, ...] = (32, 64, 128, 256), cond_dim: int = 0,
                 decoder: nn.Module | None = None, dropout: float = 0.0, cond_every_layer: bool = False,
                 encoder: nn.Module | None = None):
        super().__init__()
        self.latent_dim = latent_dim
        self.cond_dim = cond_dim
        self.encoder = encoder if encoder is not None else Encoder(latent_dim, tuple(channels), in_ch=3 + cond_dim)
        self.decoder = decoder if decoder is not None else Decoder(latent_dim, tuple(channels), cond_dim, dropout, cond_every_layer)

    def _check_y(self, y, batch: int):
        if self.cond_dim == 0:
            if y is not None:
                raise ValueError("unconditional model got a condition y")
            return None
        if y is None or y.dim() != 2 or y.shape != (batch, self.cond_dim):
            got = None if y is None else list(y.shape)
            raise ValueError(f"condition y must be [{batch},{self.cond_dim}], got {got}")
        return y

    def encode(self, x: torch.Tensor, y: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 4 or tuple(x.shape[1:]) != IMAGE_SHAPE:
            raise ValueError(f"expected input [B,3,64,64], got {list(x.shape)}")
        y = self._check_y(y, x.shape[0])
        if y is not None:
            x = torch.cat([x, y[:, :, None, None].expand(-1, -1, *x.shape[2:])], dim=1)
        return self.encoder(x)

    @staticmethod
    def reparameterize(mu, logvar, eps: torch.Tensor | None = None, sample: bool = True):
        """z = mu + sigma * eps. sample=False returns mu (posterior mean)."""
        if not sample:
            return mu
        if eps is None:
            eps = torch.randn_like(mu)
        return mu + torch.exp(0.5 * logvar) * eps

    def decode(self, z: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        y = self._check_y(y, z.shape[0])
        return self.decoder(z if y is None else torch.cat([z, y], dim=1))

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None, sample: bool = True,
                eps: torch.Tensor | None = None) -> VAEOutput:
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar, eps=eps, sample=sample)
        return VAEOutput(x_mean=self.decode(z, y), mu=mu, logvar=logvar, z=z)

    @torch.no_grad()
    def sample(self, n: int, y: torch.Tensor | None = None, generator: torch.Generator | None = None,
               device=None) -> torch.Tensor:
        device = device or next(self.parameters()).device
        z = torch.randn(n, self.latent_dim, generator=generator).to(device)
        return self.decode(z, None if y is None else y.to(device))
