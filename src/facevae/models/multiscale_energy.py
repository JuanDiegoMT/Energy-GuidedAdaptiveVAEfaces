"""Noise-conditioned latent EBM (multi-scale correction of N(0, I)).

Noising: z = a z1 + s eps, a = cos(theta), s = sin(theta), z1 ~ q(z | x, y), eps ~ N(0, I).
Energy of the noised marginal:  U(z, theta, y) = 0.5 ||z||^2 + (a / s) e(z, theta, y)
  * theta = pi/2 (pure noise): the correction vanishes, so U is exactly the base N(0, I);
  * theta -> 0: U approaches the energy of the clean latents (smoothed by s = sin(THETA_MIN)).
Denoising score matching: grad U = E[eps | z] / s. With v = a eps - s z1 this is the same as grad_z e = E[v | z],
so training is the regression || grad_z e - v ||^2 (no Langevin chains, no negatives).
Sampling: start at N(0, I); for each level, rotate z with grad e (deterministic step), then optional MALA steps on
U at the new level. The accept test needs energy VALUES, so a plain velocity field cannot do it.
Guidance: e_w = e(null) + w (e(y) - e(null)); it is a true energy for every w.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from facevae.models.flow import make_field, shift_noise

THETA_MIN = 0.02


class MultiscaleEnergy(nn.Module):
    """e(z, theta, y) = <z, f(z, theta, y)>, f = same net as the flow's velocity (MLP, or conv net if grid > 0). Returns [B]."""

    def __init__(self, latent_dim: int, cond_dim: int = 0, hidden: int = 512, depth: int = 4, grid: int = 0,
                 attn: bool = False, context: bool = False):
        super().__init__()
        self.cond_dim = cond_dim
        self.f = make_field(latent_dim, cond_dim, hidden, depth, grid, attn, context)

    def forward(self, z, theta, y=None, keep=None, ctx=None):
        args = (z, theta * 2 / math.pi, y, keep)
        return (z * (self.f(*args) if ctx is None else self.f(*args, ctx))).sum(1)


class WithContext:
    """Fixes the coarse image of a batch, so losses and samplers can call net(z, t, y, keep) as usual.
    Dropping y (guidance) keeps the context. Use one batch per wrapper (at most 1,000 rows when sampling)."""

    def __init__(self, net, ctx):
        self.net, self.ctx = net, ctx

    def __call__(self, z, t, y=None, keep=None):
        return self.net(z, t, y, keep, self.ctx)


class Autoguided:
    """Autoguidance (Karras et al. 2024): e = e_bad + w (e_good - e_bad), both nets conditional on y.
    The weak net (smaller, shorter training) makes the same kind of errors as the good one, only worse; moving away
    from it removes them. Sample with guidance = 1: the weight is inside. A true energy for every w."""

    def __init__(self, good, bad, weight: float):
        self.good, self.bad, self.weight = good, bad, weight

    def __call__(self, z, theta, y=None, keep=None, ctx=None):
        eb = self.bad(z, theta, y, keep, ctx)
        return eb + self.weight * (self.good(z, theta, y, keep, ctx) - eb)


def denoising_loss(net, z1, y, p_uncond: float = 0.1, generator=None, shift: float = 1.0):
    b = z1.shape[0]
    eps = torch.randn(z1.shape, generator=generator)
    theta = THETA_MIN + (math.pi / 2 - THETA_MIN) * shift_noise(torch.rand(b, generator=generator), shift)
    a, s = theta.cos()[:, None], theta.sin()[:, None]
    z = (a * z1 + s * eps).requires_grad_(True)
    keep = (torch.rand(b, generator=generator) >= p_uncond).float() if y is not None else None
    grad = torch.autograd.grad(net(z, theta, y, keep).sum(), z, create_graph=True)[0]
    return (grad - (a * eps - s * z1)).pow(2).sum(1).mean()


def potential(net, z, y, theta: torch.Tensor, guidance: float = 1.0):
    """(U [B], v = grad_z e_w [B,D]) at one noise level. theta is a scalar tensor."""
    with torch.enable_grad():
        z = z if z.requires_grad else z.detach().requires_grad_(True)
        th = theta.expand(z.shape[0])
        e = net(z, th, y)
        if y is not None and guidance != 1.0:
            e_null = net(z, th, y, torch.zeros(z.shape[0]))
            e = e_null + guidance * (e - e_null)
        v = torch.autograd.grad(e.sum(), z, retain_graph=True)[0]
        return 0.5 * z.pow(2).sum(1) + theta.cos() / theta.sin() * e, v


def mala(net, z, y, theta, steps: int, step_scale: float, guidance: float, generator):
    """Metropolis-adjusted Langevin on U(., theta, y); step size h = step_scale * sin(theta)^2.
    Returns (z, mean acceptance)."""
    h, ratio = step_scale * float(theta.sin()) ** 2, theta.cos() / theta.sin()

    def both(x):
        u, v = potential(net, x, y, theta, guidance)
        return u.detach(), x + ratio * v

    u, g = both(z)
    acc = 0.0
    for _ in range(steps):
        prop = z - 0.5 * h * g + math.sqrt(h) * torch.randn(z.shape, generator=generator)
        up, gp = both(prop)
        fwd = (prop - z + 0.5 * h * g).pow(2).sum(1)
        bwd = (z - prop + 0.5 * h * gp).pow(2).sum(1)
        ok = torch.rand(z.shape[0], generator=generator).log() < u - up + (fwd - bwd) / (2 * h)
        z, u, g = torch.where(ok[:, None], prop, z), torch.where(ok, up, u), torch.where(ok[:, None], gp, g)
        acc += ok.float().mean().item() / steps
    return z, acc


def sample_multiscale(net, z0, y=None, steps: int = 100, guidance: float = 1.0, mcmc: int = 0,
                      step_scale: float = 0.2, seed: int = 0, solver: str = "euler"):
    """z0 ~ N(0, I) -> prior sample. Chunks of 1000 bound RAM. Returns (z, {"accept": mean MALA acceptance}).
    solver: "euler" (DDIM-like rotation, 1 net call per level, 1st order) or "heun" (2nd order, EDM sampler:
    Euler predictor, then the mean of the gradients at both ends of the level; 2 calls per level)."""
    if solver not in ("euler", "heun"):
        raise ValueError(f"solver must be euler or heun, not {solver}")
    g = torch.Generator().manual_seed(seed)
    grid = torch.linspace(math.pi / 2, THETA_MIN, steps + 1)
    out, accs = [], []
    for i in range(0, len(z0), 1000):
        z, yy = z0[i:i + 1000].clone(), None if y is None else y[i:i + 1000]
        for k in range(steps):
            _, v = potential(net, z, yy, grid[k], guidance)
            d = grid[k] - grid[k + 1]
            if solver == "heun":  # plain trapezoid rule on dz/dtheta = v (the rotation below is only 1st order)
                _, v2 = potential(net, (z - d * v).detach(), yy, grid[k + 1], guidance)
                z = (z - d * (v + v2) / 2).detach()
            else:
                z = (d.cos() * z - d.sin() * v).detach()
            if mcmc:
                z, acc = mala(net, z, yy, grid[k + 1], mcmc, step_scale, guidance, g)
                accs.append(acc)
        out.append(z.detach())
    return torch.cat(out), {"accept": sum(accs) / len(accs) if accs else None}
