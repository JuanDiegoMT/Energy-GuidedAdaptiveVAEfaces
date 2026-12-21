"""Noise-conditioned (multi-scale) latent EBM: exact identities, training, MALA sampler, pipeline."""
import math

import pytest
import torch


class _Gauss(torch.nn.Module):
    """Exact e for data z1 ~ N(0, s2 I): marginal var V = a^2 s2 + s^2, U = |z|^2 / (2V)
    and U = |z|^2/2 + (a/s) e  ->  e = (s/a) |z|^2 (1/V - 1) / 2."""
    cond_dim = 0

    def __init__(self, s2):
        super().__init__()
        self.s2 = s2

    def forward(self, z, theta, y=None, keep=None):
        a, s = theta.cos(), theta.sin()
        return s / a * z.pow(2).sum(1) * (1 / (a * a * self.s2 + s * s) - 1) / 2


def test_exact_energy_gives_exact_samples():
    from facevae.models.multiscale_energy import sample_multiscale
    z0 = torch.randn(20000, 2, generator=torch.Generator().manual_seed(0))
    for mcmc in (0, 2):
        z, info = sample_multiscale(_Gauss(0.25), z0, None, steps=100, mcmc=mcmc, seed=1)
        assert z.var(0).sub(0.25).abs().max() < 0.02  # plus theta_min noise ~ 4e-4
        assert not z.requires_grad
    assert 0.5 < info["accept"] <= 1.0


def test_mala_corrects_a_wrong_start():
    """Start every level far from the target: MALA alone must reach N(0, V)."""
    from facevae.models.multiscale_energy import mala
    th = torch.tensor(0.6)
    v = math.cos(0.6) ** 2 * 0.25 + math.sin(0.6) ** 2
    z, acc = mala(_Gauss(0.25), torch.full((5000, 2), 2.0), None, th, steps=200, step_scale=0.5, guidance=1.0,
                  generator=torch.Generator().manual_seed(0))
    assert z.mean(0).abs().max() < 0.05 and abs(z.var().item() - v) < 0.03 and 0 < acc <= 1


def test_base_is_exact_at_full_noise_and_guidance_is_linear():
    from facevae.models.multiscale_energy import MultiscaleEnergy, potential
    torch.manual_seed(0)
    net = MultiscaleEnergy(4, 2, hidden=16, depth=3)
    z, y = torch.randn(5, 4), torch.tensor([[1.0, 0.0]] * 5)
    u, _ = potential(net, z, y, torch.tensor(math.pi / 2), 1.0)
    torch.testing.assert_close(u, 0.5 * z.pow(2).sum(1), atol=1e-5, rtol=0)  # N(0, I), correction vanishes
    th = torch.tensor(0.7)
    (u0, v0), (u1, v1), (u3, v3) = (potential(net, z, y, th, w) for w in (0.0, 1.0, 3.0))
    torch.testing.assert_close(u3 - u0, 3 * (u1 - u0))
    torch.testing.assert_close(v3 - v0, 3 * (v1 - v0))
    g = torch.autograd.functional.jacobian(lambda a: potential(net, a, y, th, 3.0)[0].sum(), z)
    torch.testing.assert_close(g, z + v3 * th.cos() / th.sin())  # sampler drift = gradient of the energy


def test_training_learns_conditional_means():
    from facevae.models.multiscale_energy import MultiscaleEnergy, denoising_loss, sample_multiscale
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    m = torch.tensor([[1.5, 0.0], [-1.5, 1.0]])
    net = MultiscaleEnergy(2, 2, hidden=64, depth=3)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(1200):
        k = torch.randint(0, 2, (256,), generator=g)
        y = torch.nn.functional.one_hot(k, 2).float()
        loss = denoising_loss(net, m[k] + 0.2 * torch.randn(256, 2, generator=g), y, 0.1, g)
        opt.zero_grad()
        loss.backward()
        opt.step()
    for k in range(2):
        y = torch.nn.functional.one_hot(torch.full((1000,), k), 2).float()
        z, _ = sample_multiscale(net, torch.randn(1000, 2, generator=g), y, steps=50, mcmc=1)
        torch.testing.assert_close(z.mean(0), m[k], atol=0.15, rtol=0)


def test_pipeline(tmp_path):
    from facevae.cli import main
    from facevae.config import load_config
    from facevae.data.synthetic import make_synthetic_dataset
    from facevae.evaluation.protocol import generate, multiscale_prior
    from facevae.training.flow import load_flow
    from facevae.training.loop import train
    from facevae.training.multiscale_ebm import load_multiscale
    mp = make_synthetic_dataset(tmp_path / "d", n=16, attributes=["Smiling", "Eyeglasses"], seed=0)
    ck = train(load_config(None, {
        "name": "c", "output_dir": str(tmp_path / "r"),
        "data": {"manifest": str(mp), "attributes": ["Smiling", "Eyeglasses"], "batch_size": 4},
        "model": {"latent_dim": 8, "channels": [8, 16, 32, 64], "conditional": True},
        "train": {"max_steps": 2, "device": "cpu"}})) / "checkpoint.pt"
    assert main(["train-ms-ebm", "--config", "configs/ms_ebm.yaml", "--set", f"cvae_checkpoint={ck}", "--set",
                 "max_steps=2", "--set", "batch_size=4", "--set", f"output_dir={tmp_path / 'r'}", "--set", "hidden=8"]) == 0
    path = next((tmp_path / "r").glob("ms_ebm-*/flow.pt"))
    net, _ = load_multiscale(path)
    with pytest.raises(ValueError):
        load_flow(path)  # an energy file must not load as a velocity net
    from facevae.cli import _load_model
    model, _ = _load_model(ck)
    y, z = torch.tensor([[1.0, 0.0]] * 4), torch.randn(4, 8)
    prior = multiscale_prior(net, steps=3, guidance=2.0, mcmc=1, seed=0)
    a, b = (generate(model, z, y, flow=prior) for _ in range(2))
    assert a.shape == (4, 3, 64, 64)
    torch.testing.assert_close(a, b)  # same noise every call: flip sweeps stay matched


def test_heun_is_more_accurate_than_euler_with_few_steps():
    """Heun (2nd order, EDM sampler) with 10 levels is closer to a 1,000-level reference than Euler with 10 levels."""
    from facevae.models.multiscale_energy import sample_multiscale
    net = _Gauss(0.25)
    z0 = torch.randn(4000, 2, generator=torch.Generator().manual_seed(0))
    ref, _ = sample_multiscale(net, z0, None, steps=1000)
    euler, _ = sample_multiscale(net, z0, None, steps=10)
    heun, _ = sample_multiscale(net, z0, None, steps=10, solver="heun")
    e_euler, e_heun = (euler - ref).abs().mean().item(), (heun - ref).abs().mean().item()
    assert e_heun < 0.5 * e_euler, (e_heun, e_euler)
    with pytest.raises(ValueError):
        sample_multiscale(net, z0, None, steps=2, solver="rk4")
