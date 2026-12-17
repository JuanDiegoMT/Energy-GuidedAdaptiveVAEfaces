"""Stage 5C: MC dropout and calibration.

Predicted quantity: decoder mean image x_mean(z, y). With z and y FIXED, the spread over dropout masks
approximates epistemic (model) uncertainty of x_mean. Varying z instead measures generative diversity.
Neither is observation noise (sigma = 0.1 is fixed) and neither is a calibrated confidence interval.
Only dropout layers are switched to train mode; every other module stays in eval mode, no parameters change.
"""
from __future__ import annotations

import contextlib

import torch


@contextlib.contextmanager
def dropout_active(model):
    drops = [m for m in model.modules() if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d))]
    states = [m.training for m in drops]
    try:
        for m in drops:
            m.train()
        yield len(drops)
    finally:
        for m, s in zip(drops, states):
            m.train(s)


@torch.no_grad()
def mc_decode(model, z, y, n: int, generator_seed: int | None = None):
    """Returns (mean [B,...], var [B,...] (population), samples [n,B,...])."""
    if generator_seed is not None:
        torch.manual_seed(generator_seed)
    with dropout_active(model) as k:
        if k == 0:
            raise ValueError("model has no dropout layers; MC dropout needs dropout > 0")
        s = torch.stack([model.decode(z, y) for _ in range(n)])
    return s.mean(0), s.var(0, unbiased=False), s


def expected_calibration_error(p: torch.Tensor, y: torch.Tensor, bins: int = 10) -> float:
    """Binary ECE: sum_b |B_b|/N * |mean(y in b) - mean(p in b)|, equal-width bins on p."""
    p, y = p.flatten().float().contiguous(), y.flatten().float()
    edges = torch.linspace(0, 1, bins + 1)
    idx = torch.bucketize(p, edges[1:-1], right=True)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.float().mean().item() * abs(y[m].mean().item() - p[m].mean().item())
    return ece
