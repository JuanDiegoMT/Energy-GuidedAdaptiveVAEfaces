"""Spatial latent: z is a grid [C, G, G] instead of one vector. It is stored flat, [B, D] with D = C*G*G, so the KL,
the priors, the samplers and the evaluation code need no change.

Encoder: strided convs 64 -> G, then residual blocks (no dense bottleneck). y enters as constant channels.
Decoder: residual blocks at G x G, then nearest upsample + conv (no transposed conv: avoids grid texture).
SpatialVelocity: residual conv net on the latent grid, used as velocity (flow) or inside the energy <z, f(z)>.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from facevae.models.flow import time_embedding


def grid_channels(latent_dim: int, grid: int) -> int:
    if grid not in (4, 8, 16, 32) or latent_dim % (grid * grid):
        raise ValueError(f"latent_grid must be 4, 8, 16 or 32 and divide latent_dim ({latent_dim}, grid {grid})")
    return latent_dim // (grid * grid)


def _maps(y: torch.Tensor, g: int) -> torch.Tensor:
    return y[:, :, None, None].expand(-1, -1, g, g)


class ResBlock(nn.Module):
    def __init__(self, c: int, emb: int = 0):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(math.gcd(8, c), c), nn.Conv2d(c, c, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(math.gcd(8, c), c), nn.Conv2d(c, c, 3, padding=1)
        self.emb = nn.Linear(emb, 2 * c) if emb else None

    def forward(self, h, e=None):
        r = self.n2(self.c1(F.silu(self.n1(h))))
        if self.emb is not None:
            scale, shift = self.emb(e)[:, :, None, None].chunk(2, 1)
            r = r * (1 + scale) + shift
        return h + self.c2(F.silu(r))


class SpatialEncoder(nn.Module):
    """channels[0..n-1] for the n = log2(64 / G) strided convs; channels[-1] for the blocks at G x G."""

    def __init__(self, latent_dim: int, channels, grid: int, in_ch: int = 3):
        super().__init__()
        zc, n = grid_channels(latent_dim, grid), int(math.log2(64 // grid))
        layers, c_in = [], in_ch
        for c in channels[:n]:
            layers += [nn.Conv2d(c_in, c, 4, stride=2, padding=1), nn.SiLU()]
            c_in = c
        top = channels[-1]
        self.net = nn.Sequential(*layers, nn.Conv2d(c_in, top, 3, padding=1), ResBlock(top), ResBlock(top),
                                 nn.GroupNorm(math.gcd(8, top), top), nn.SiLU(), nn.Conv2d(top, 2 * zc, 1))

    def forward(self, x):
        mu, logvar = self.net(x).chunk(2, dim=1)
        return mu.flatten(1), logvar.flatten(1).clamp(-30.0, 20.0)


class SpatialDecoder(nn.Module):
    """Input [B, D + K] = concat(flat z, y), same contract as the vector decoder."""

    def __init__(self, latent_dim: int, channels, grid: int, cond_dim: int = 0):
        super().__init__()
        self.latent_dim, self.grid, self.zc = latent_dim, grid, grid_channels(latent_dim, grid)
        n, top = int(math.log2(64 // grid)), channels[-1]
        self.inp = nn.Conv2d(self.zc + cond_dim, top, 3, padding=1)
        self.blocks = nn.Sequential(ResBlock(top), ResBlock(top))
        ups, c_in = [], top
        for c in list(channels[:n])[::-1]:
            ups += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c_in, c, 3, padding=1), nn.SiLU(),
                    nn.Conv2d(c, c, 3, padding=1), nn.SiLU()]
            c_in = c
        self.up = nn.Sequential(*ups, nn.Conv2d(c_in, 3, 3, padding=1))

    def forward(self, zy):
        z, y = zy[:, :self.latent_dim], zy[:, self.latent_dim:]
        h = torch.cat([z.view(-1, self.zc, self.grid, self.grid), _maps(y, self.grid)], 1)
        return torch.sigmoid(self.up(self.blocks(self.inp(h))))


class SelfAttention(nn.Module):
    """Multi-head self-attention over the grid cells (residual, zero-init output). Written out by hand because the
    energy loss needs second derivatives."""

    def __init__(self, c: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.norm, self.qkv, self.out = nn.GroupNorm(math.gcd(8, c), c), nn.Linear(c, 3 * c), nn.Linear(c, c)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h):
        b, c, g, _ = h.shape
        x = self.norm(h).flatten(2).transpose(1, 2)  # [B, cells, C]
        q, k, v = self.qkv(x).view(b, g * g, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-1, -2) / math.sqrt(c // self.heads)).softmax(-1)
        return h + self.out((a @ v).transpose(1, 2).reshape(b, g * g, c)).transpose(1, 2).view(b, c, g, g)


class SpatialVelocity(nn.Module):
    """f(z, t, y): conv residual net on the grid; learned position map; t, y and a global mean of the features
    modulate every block, so far cells can agree (hair, pose, light). Same call contract as VelocityNet.
    A 16 x 16 latent is folded to 8 x 8 with 4x channels (lossless 2 x 2 patches): about 4x cheaper.
    A 32 x 32 latent is folded the same way with 4 x 4 patches."""

    def __init__(self, latent_dim: int, cond_dim: int, hidden: int, depth: int, grid: int, t_dim: int = 32,
                 attn: bool = False, context: bool = False):
        super().__init__()
        self.latent_dim, self.cond_dim, self.t_dim, self.grid = latent_dim, cond_dim, t_dim, grid
        self.fold = max(1, grid // 8)
        g = grid // self.fold
        self.zc, emb = grid_channels(latent_dim, grid), 2 * hidden
        c = self.zc * self.fold ** 2
        self.emb = nn.Sequential(nn.Linear(t_dim + (cond_dim + 1 if cond_dim else 0), emb), nn.SiLU(), nn.Linear(emb, emb))
        self.glob = nn.ModuleList(nn.Linear(hidden, emb) for _ in range(depth))
        self.context, self.g = context, g  # context: coarse RGB image 64 x 64, folded to g x g patches
        self.inp = nn.Conv2d(c + (3 * (64 // g) ** 2 if context else 0), hidden, 3, padding=1)
        self.pos = nn.Parameter(torch.zeros(1, hidden, g, g))
        self.blocks = nn.ModuleList(ResBlock(hidden, emb) for _ in range(depth))
        if attn:
            self.attn = nn.ModuleList(SelfAttention(hidden) for _ in range(depth))
        self.has_attn = attn
        self.norm, self.out = nn.GroupNorm(math.gcd(8, hidden), hidden), nn.Conv2d(hidden, c, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z, t, y=None, keep=None, ctx=None):
        if self.context != (ctx is not None):
            raise ValueError("this net was built " + ("with" if self.context else "without") + " a context image")
        b, parts = z.shape[0], [time_embedding(t, self.t_dim)]
        if self.cond_dim:
            if y is None:
                y, keep = torch.zeros(b, self.cond_dim), torch.zeros(b)
            elif keep is None:
                keep = torch.ones(b)
            if y.shape != (b, self.cond_dim):
                raise ValueError(f"condition y must be [{b},{self.cond_dim}]")
            parts += [y * keep[:, None], keep[:, None]]
        e = self.emb(torch.cat(parts, 1))
        h = F.pixel_unshuffle(z.view(b, self.zc, self.grid, self.grid), self.fold)
        if self.context:
            h = torch.cat([h, F.pixel_unshuffle(2 * ctx - 1, 64 // self.g)], 1)
        h = self.inp(h) + self.pos
        for i, (block, glob) in enumerate(zip(self.blocks, self.glob)):
            h = block(h, F.silu(e + glob(h.mean((2, 3)))))
            if self.has_attn:
                h = self.attn[i](h)
        return F.pixel_shuffle(self.out(F.silu(self.norm(h))), self.fold).flatten(1)
