"""Stage 5A: soft decoder routing (mixture of decoder experts).

h = concat(z, y) [B, D+K]   (only information available at generation time)
gates g = softmax(W h + b)  [B, E], sum_e g_e = 1
x_mean = sum_e g_e * expert_e(h)   [B,3,64,64]; each expert output is in [0,1], so the mix is too.
All experts run for every input: soft routing does NOT save compute.
One expert -> gate = 1 -> identical to a plain decoder.
"""
from __future__ import annotations

import torch
from torch import nn

from facevae.models.vae import Decoder


def gate_entropy(g: torch.Tensor) -> torch.Tensor:
    """Mean over the batch of -sum_e g_e log g_e (nats)."""
    return -(g * torch.log(g.clamp_min(1e-12))).sum(1).mean()


def balance_penalty(g: torch.Tensor) -> torch.Tensor:
    """Load-balance penalty E * sum_e (mean_b g_be)^2 (soft-gate form of the Switch auxiliary loss).
    Equals 1 when batch usage is uniform, E when one expert takes everything."""
    usage = g.mean(0)
    return len(usage) * usage.pow(2).sum()


class RoutedDecoder(nn.Module):
    def __init__(self, latent_dim: int, channels, cond_dim: int = 0, n_experts: int = 4, dropout: float = 0.0,
                 cond_every_layer: bool = False):
        super().__init__()
        self.experts = nn.ModuleList(Decoder(latent_dim, tuple(channels), cond_dim, dropout, cond_every_layer)
                                     for _ in range(n_experts))
        self.gate = nn.Linear(latent_dim + cond_dim, n_experts)
        self.last_gates: torch.Tensor | None = None

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        g = torch.softmax(self.gate(h), dim=1)
        self.last_gates = g
        outs = torch.stack([e(h) for e in self.experts], dim=1)  # [B,E,3,64,64]
        return (g[:, :, None, None, None] * outs).sum(1)
