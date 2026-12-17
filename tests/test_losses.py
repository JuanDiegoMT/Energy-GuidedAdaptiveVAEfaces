"""Loss contracts: explicit reductions checked against torch.distributions."""
import math

import torch
from torch.distributions import Normal, kl_divergence

from facevae.losses import gaussian_nll, kl_per_dim, kl_std_normal, vae_loss
from facevae.models.vae import VAEOutput


def test_kl_matches_torch_distributions():
    g = torch.Generator().manual_seed(0)
    mu = torch.randn(5, 7, generator=g)
    logvar = torch.randn(5, 7, generator=g)
    q = Normal(mu, torch.exp(0.5 * logvar))
    p = Normal(torch.zeros_like(mu), torch.ones_like(mu))
    ref = kl_divergence(q, p).sum(dim=1)
    torch.testing.assert_close(kl_std_normal(mu, logvar), ref)
    torch.testing.assert_close(kl_per_dim(mu, logvar), kl_divergence(q, p).mean(dim=0))


def test_kl_is_zero_for_prior():
    mu, logvar = torch.zeros(3, 4), torch.zeros(3, 4)
    assert torch.allclose(kl_std_normal(mu, logvar), torch.zeros(3))


def test_gaussian_nll_sums_pixels_per_example():
    g = torch.Generator().manual_seed(1)
    x = torch.rand(4, 3, 8, 8, generator=g)
    m = torch.rand(4, 3, 8, 8, generator=g)
    s = 0.1
    ref = -Normal(m, s).log_prob(x).flatten(1).sum(1)
    out = gaussian_nll(x, m, s)
    assert out.shape == (4,)
    torch.testing.assert_close(out, ref)
    # relation to squared error: NLL = SSE / (2 s^2) + D * log(s * sqrt(2 pi))
    d = x[0].numel()
    sse = ((x - m) ** 2).flatten(1).sum(1)
    torch.testing.assert_close(out, sse / (2 * s * s) + d * math.log(s * math.sqrt(2 * math.pi)))


def test_beta_scales_only_kl_term():
    g = torch.Generator().manual_seed(2)
    x = torch.rand(2, 3, 8, 8, generator=g)
    out = VAEOutput(
        x_mean=torch.rand(2, 3, 8, 8, generator=g),
        mu=torch.randn(2, 4, generator=g),
        logvar=torch.randn(2, 4, generator=g),
        z=torch.randn(2, 4, generator=g),
    )
    l1 = vae_loss(x, out, beta=1.0, obs_std=0.1)
    l4 = vae_loss(x, out, beta=4.0, obs_std=0.1)
    torch.testing.assert_close(l1.recon_nll, l4.recon_nll)
    torch.testing.assert_close(l4.total - l1.total, 3.0 * l1.kl)
    torch.testing.assert_close(l1.total, l1.recon_nll + l1.kl)
