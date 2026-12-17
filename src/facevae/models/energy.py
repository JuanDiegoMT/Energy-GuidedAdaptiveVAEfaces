"""Latent energy correction for a frozen CVAE.

p_psi(z | y) = p0(z) exp(-E_psi(z, y)) / Z_psi(y),  p0 = N(0, I)
U_psi(z, y)  = 0.5 ||z||^2 + E_psi(z, y)   (total potential, constant omitted)
E is the learned correction only; samplers must use U (base term included).
Shapes: z [B,D], y [B,K] or None -> E [B].
"""
from __future__ import annotations

import torch
from torch import nn


class EnergyNet(nn.Module):
    def __init__(self, latent_dim: int, cond_dim: int = 0, hidden: int = 256):
        super().__init__()
        self.cond_dim = cond_dim
        self.net = nn.Sequential(nn.Linear(latent_dim + cond_dim, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, z: torch.Tensor, y: torch.Tensor | None) -> torch.Tensor:
        if self.cond_dim:
            if y is None or y.shape != (z.shape[0], self.cond_dim):
                raise ValueError(f"energy condition y must be [{z.shape[0]},{self.cond_dim}]")
            z = torch.cat([z, y], dim=1)
        return self.net(z).squeeze(1)


def total_potential(energy: EnergyNet, z: torch.Tensor, y: torch.Tensor | None) -> torch.Tensor:
    return 0.5 * z.pow(2).sum(1) + energy(z, y)
