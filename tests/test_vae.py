"""Baseline VAE wiring: shapes, reparameterization, gradients, sampling."""
import pytest
import torch

from facevae.models.vae import VAE

SMALL = dict(latent_dim=8, channels=(8, 16, 32, 64))


def test_shapes_and_output_range():
    model = VAE(**SMALL)
    x = torch.rand(3, 3, 64, 64)
    out = model(x)
    assert out.x_mean.shape == (3, 3, 64, 64)
    assert out.mu.shape == out.logvar.shape == out.z.shape == (3, 8)
    assert out.x_mean.min() >= 0 and out.x_mean.max() <= 1


def test_reparameterize_uses_injected_noise():
    model = VAE(**SMALL)
    mu, logvar = torch.randn(2, 8), torch.randn(2, 8)
    eps = torch.randn(2, 8)
    z = model.reparameterize(mu, logvar, eps=eps)
    torch.testing.assert_close(z, mu + torch.exp(0.5 * logvar) * eps)
    # deterministic mode returns the posterior mean
    torch.testing.assert_close(model.reparameterize(mu, logvar, sample=False), mu)


def test_gradients_reach_encoder_and_decoder():
    model = VAE(**SMALL)
    out = model(torch.rand(2, 3, 64, 64))
    (out.x_mean.sum() + out.mu.sum() + out.logvar.sum()).backward()
    for part in (model.encoder, model.decoder):
        grads = [p.grad for p in part.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert any(g.abs().sum() > 0 for g in grads)


def test_batch_size_one_and_sample():
    model = VAE(**SMALL)
    assert model(torch.rand(1, 3, 64, 64)).x_mean.shape == (1, 3, 64, 64)
    g = torch.Generator().manual_seed(0)
    s1 = model.sample(4, generator=g)
    s2 = model.sample(4, generator=torch.Generator().manual_seed(0))
    assert s1.shape == (4, 3, 64, 64)
    torch.testing.assert_close(s1, s2)


def test_rejects_wrong_input_shape():
    with pytest.raises(ValueError, match="64"):
        VAE(**SMALL)(torch.rand(2, 3, 32, 32))
