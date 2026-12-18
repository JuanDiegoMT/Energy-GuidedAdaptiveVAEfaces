"""Latent diagnostics.

Active units (Burda et al., 2016): dimension j is active if
Var_x( E_q[z_j | x] ) > threshold (default 0.01), measured on a held-out set.
"""
from __future__ import annotations

import torch

from facevae.losses import kl_per_dim, vae_loss


@torch.no_grad()
def evaluate(model, loader, beta: float, obs_std: float, device, threshold: float = 0.01) -> dict:
    model.eval()
    n, sums, mus, logvars = 0, {"total": 0.0, "recon_nll": 0.0, "kl": 0.0, "mse_pm": 0.0}, [], []
    g = torch.Generator().manual_seed(1234)  # fixed noise: comparable stochastic validation
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["attributes"].to(device) if getattr(model, "cond_dim", 0) else None
        mu, logvar = model.encode(x, y)
        eps = torch.randn(mu.shape, generator=g).to(device)
        out = model(x, y, eps=eps)
        loss = vae_loss(x, out, beta, obs_std)
        b = x.shape[0]
        sums["total"] += loss.total.item() * b
        sums["recon_nll"] += loss.recon_nll.item() * b
        sums["kl"] += loss.kl.item() * b
        sums["mse_pm"] += ((model.decode(mu, y) - x) ** 2).mean().item() * b  # posterior-mean recon
        mus.append(mu.cpu())
        logvars.append(logvar.cpu())
        n += b
    model.train()
    if n == 0:
        return {}
    mu_all = torch.cat(mus)
    var = mu_all.var(dim=0, unbiased=True) if n > 1 else torch.zeros(mu_all.shape[1])
    return {
        "loss": sums["total"] / n, "recon_nll": sums["recon_nll"] / n, "kl": sums["kl"] / n,
        "mse_pixel_posterior_mean": sums["mse_pm"] / n, "n": n,
        "active_units": int((var > threshold).sum()), "active_threshold": threshold,
        "kl_per_dim": kl_per_dim(mu_all, torch.cat(logvars)).tolist(),
    }


def high_frequency_energy(x: torch.Tensor) -> float:
    """Mean squared 4-neighbour Laplacian of the grey image. Sharpness proxy that needs no pretrained net.
    Noise and artefacts raise it too, so compare with real images; higher is not always better."""
    g = x.mean(1)
    lap = 4 * g[:, 1:-1, 1:-1] - g[:, :-2, 1:-1] - g[:, 2:, 1:-1] - g[:, 1:-1, :-2] - g[:, 1:-1, 2:]
    return lap.pow(2).mean().item()
