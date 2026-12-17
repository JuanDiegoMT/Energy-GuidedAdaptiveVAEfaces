"""Stage 3: conditional VAE wiring (y reaches encoder and decoder, gradients, errors, sweeps)."""
import pytest
import torch

from facevae.config import load_config
from facevae.data.synthetic import make_synthetic_dataset
from facevae.models.vae import VAE
from facevae.training.loop import train

SMALL = dict(latent_dim=8, channels=(8, 16, 32, 64))


def test_condition_reaches_encoder_and_decoder():
    torch.manual_seed(0)
    m = VAE(**SMALL, cond_dim=3)
    x = torch.rand(2, 3, 64, 64)
    y0, y1 = torch.zeros(2, 3), torch.ones(2, 3)
    mu0, _ = m.encode(x, y0)
    mu1, _ = m.encode(x, y1)
    assert not torch.allclose(mu0, mu1)
    z = torch.randn(2, 8)
    assert not torch.allclose(m.decode(z, y0), m.decode(z, y1))


def test_condition_gradients_flow_and_shapes():
    m = VAE(**SMALL, cond_dim=3)
    x, y = torch.rand(2, 3, 64, 64), torch.tensor([[1., 0, 1], [0, 1, 0]], requires_grad=True)
    out = m(x, y)
    assert out.x_mean.shape == (2, 3, 64, 64)
    out.x_mean.sum().backward()
    assert y.grad is not None and y.grad.abs().sum() > 0
    assert m.encoder.conv[0].weight.grad.abs().sum() > 0


def test_malformed_conditions_raise():
    m = VAE(**SMALL, cond_dim=3)
    x = torch.rand(2, 3, 64, 64)
    with pytest.raises(ValueError, match="condition"):
        m(x)  # missing y
    with pytest.raises(ValueError, match="condition"):
        m(x, torch.zeros(2, 2))  # wrong K
    with pytest.raises(ValueError, match="condition"):
        VAE(**SMALL)(x, torch.zeros(2, 3))  # unconditional model given y


def test_conditional_sample_seeded():
    m = VAE(**SMALL, cond_dim=2).eval()
    y = torch.tensor([[1., 0], [0, 1]])
    a = m.sample(2, y=y, generator=torch.Generator().manual_seed(3))
    b = m.sample(2, y=y, generator=torch.Generator().manual_seed(3))
    torch.testing.assert_close(a, b)


def test_condition_sweep_keeps_z_fixed():
    from facevae.sampling.gaussian import condition_sweep
    m = VAE(**SMALL, cond_dim=3).eval()
    z = torch.randn(4, 8)
    ys, imgs = condition_sweep(m, z, attr_index=1)
    assert imgs.shape == (8, 3, 64, 64) and ys.shape == (8, 3)
    assert ys[:4, 1].eq(0).all() and ys[4:, 1].eq(1).all()


def test_conditional_training_runs(tmp_path):
    mp = make_synthetic_dataset(tmp_path / "d", n=16, attributes=["Smiling", "Eyeglasses"], seed=0)
    cfg = load_config(None, {"name": "c", "output_dir": str(tmp_path / "r"),
                             "data": {"manifest": str(mp), "attributes": ["Smiling", "Eyeglasses"], "batch_size": 4},
                             "model": {"latent_dim": 8, "channels": [8, 16, 32, 64], "conditional": True},
                             "train": {"max_steps": 3, "device": "cpu"}})
    run = train(cfg)
    assert (run / "samples.png").is_file() and (run / "checkpoint.pt").is_file()
