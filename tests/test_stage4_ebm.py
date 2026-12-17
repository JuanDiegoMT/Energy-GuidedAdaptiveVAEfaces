"""Stage 4: latent energy model and unadjusted Langevin sampler."""
import torch

from facevae.models.energy import EnergyNet, total_potential
from facevae.sampling.langevin import langevin


def _gauss_potential(m, s2):
    # U(z) = 0.5 ||z - m||^2 / s2  -> target N(m, s2 I)
    return lambda z, y: 0.5 * ((z - m) ** 2).sum(1) / s2


def test_langevin_matches_gaussian_target_with_ula_bias():
    """Exact ULA stationary law for this potential: N(m, s2 / (1 - h / (2 s2)))."""
    m, s2, h = torch.tensor([1.0, -2.0]), 0.5, 0.05
    z0 = torch.randn(20000, 2, generator=torch.Generator().manual_seed(0))
    z, _ = langevin(_gauss_potential(m, s2), z0, None, steps=300, step_size=h,
                    generator=torch.Generator().manual_seed(1))
    var_ula = s2 / (1 - h / (2 * s2))
    # tolerances: about 5 standard errors (SE mean = sqrt(var/n) ≈ 0.005, SE var ≈ var*sqrt(2/n) ≈ 0.005)
    torch.testing.assert_close(z.mean(0), m, atol=0.03, rtol=0)
    torch.testing.assert_close(z.var(0), torch.full((2,), var_ula), atol=0.03, rtol=0)


def test_zero_steps_returns_init_and_rng_reproducible():
    pot = _gauss_potential(torch.zeros(3), 1.0)
    z0 = torch.randn(5, 3)
    z, _ = langevin(pot, z0, None, steps=0, step_size=0.1)
    torch.testing.assert_close(z, z0)
    a, _ = langevin(pot, z0, None, steps=5, step_size=0.1, generator=torch.Generator().manual_seed(7))
    b, _ = langevin(pot, z0, None, steps=5, step_size=0.1, generator=torch.Generator().manual_seed(7))
    torch.testing.assert_close(a, b)


def test_langevin_finite_detached_and_frozen_weights_unchanged():
    torch.manual_seed(0)
    e = EnergyNet(4, 2, hidden=16)
    before = {k: v.clone() for k, v in e.state_dict().items()}
    y = torch.tensor([[1., 0]] * 6)
    z, diag = langevin(lambda z, y: total_potential(e, z, y), torch.randn(6, 4), y, steps=20, step_size=0.01)
    assert torch.isfinite(z).all() and z.grad_fn is None and not z.requires_grad
    assert all(p.grad is None for p in e.parameters())
    for k, v in e.state_dict().items():
        torch.testing.assert_close(v, before[k])
    assert len(diag["potential"]) == 20 and len(diag["grad_norm"]) == 20


def test_total_potential_includes_gaussian_base():
    e = EnergyNet(3, 0, hidden=8)
    torch.nn.init.zeros_(e.net[-1].weight)
    torch.nn.init.zeros_(e.net[-1].bias)  # E = 0  ->  U = 0.5 ||z||^2
    z = torch.randn(4, 3)
    torch.testing.assert_close(total_potential(e, z, None), 0.5 * (z ** 2).sum(1))


def test_energy_conditions_on_y_and_returns_b():
    e = EnergyNet(4, 3, hidden=16)
    z = torch.randn(5, 4)
    a, b = e(z, torch.zeros(5, 3)), e(z, torch.ones(5, 3))
    assert a.shape == (5,) and not torch.allclose(a, b)


def test_ebm_loss_contrast_sign():
    from facevae.training.ebm import ebm_loss
    e = EnergyNet(2, 0, hidden=8)
    pos, neg = torch.randn(8, 2), torch.randn(8, 2) * 3
    out = ebm_loss(e, pos, neg, None, reg=0.0)
    torch.testing.assert_close(out["loss"], e(pos, None).mean() - e(neg, None).mean())


def test_train_ebm_pipeline_on_synthetic(tmp_path):
    from facevae.config import load_config
    from facevae.data.synthetic import make_synthetic_dataset
    from facevae.training.ebm import load_ebm_config, load_energy, train_ebm
    from facevae.training.loop import train
    mp = make_synthetic_dataset(tmp_path / "d", n=16, attributes=["Smiling", "Eyeglasses"], seed=0)
    cfg = load_config(None, {"name": "c", "output_dir": str(tmp_path / "r"),
                             "data": {"manifest": str(mp), "attributes": ["Smiling", "Eyeglasses"], "batch_size": 4},
                             "model": {"latent_dim": 8, "channels": [8, 16, 32, 64], "conditional": True},
                             "train": {"max_steps": 2, "device": "cpu"}})
    ck = train(cfg) / "checkpoint.pt"
    before = torch.load(ck, weights_only=True)["model"]
    ecfg = load_ebm_config(None, {"cvae_checkpoint": str(ck), "output_dir": str(tmp_path / "r"), "max_steps": 3,
                                  "batch_size": 8, "hidden": 16, "langevin_steps": 3, "log_every": 1})
    run = train_ebm(ecfg)
    e, meta = load_energy(run / "energy.pt")
    assert meta["provenance"]["n"] > 0 and len(meta["cvae_sha256"]) == 64
    after = torch.load(ck, weights_only=True)["model"]
    for k in before:
        torch.testing.assert_close(before[k], after[k])  # CVAE frozen
    from facevae.cli import main
    out = tmp_path / "ebm.png"
    assert main(["ebm-sample", str(ck), str(run / "energy.pt"), "--n", "8", "--steps", "3", "--out", str(out)]) == 0
    assert out.is_file()
