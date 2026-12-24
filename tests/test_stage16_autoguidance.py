"""Autoguidance (Karras et al. 2024) for the detail EBM: guide the good energy with a weaker one,
e_w = e_bad(y) + w (e_good(y) - e_bad(y)), instead of with the unconditional e_good(null)."""
import pytest
import torch


def test_autoguided_energy_blends_two_nets():
    from facevae.models.multiscale_energy import Autoguided, MultiscaleEnergy, WithContext
    torch.manual_seed(0)
    good, bad = MultiscaleEnergy(8, 2, 16, 1), MultiscaleEnergy(8, 2, 16, 1)
    z, t, y = torch.randn(4, 8), torch.rand(4), torch.zeros(4, 2)
    eg, eb = good(z, t, y), bad(z, t, y)
    torch.testing.assert_close(Autoguided(good, bad, 2.5)(z, t, y), eb + 2.5 * (eg - eb))
    torch.testing.assert_close(Autoguided(good, bad, 1.0)(z, t, y), eg)  # w = 1: the good net alone
    # the coarse image reaches both nets
    g2, b2 = MultiscaleEnergy(512, 2, 8, 1, 16, False, True), MultiscaleEnergy(512, 2, 8, 1, 16, False, True)
    zc, c = torch.randn(2, 512), torch.rand(2, 3, 64, 64)
    a = WithContext(Autoguided(g2, b2, 2.0), c)(zc, t[:2], y[:2])
    eg2, eb2 = g2(zc, t[:2], y[:2], None, c), b2(zc, t[:2], y[:2], None, c)
    torch.testing.assert_close(a, eb2 + 2.0 * (eg2 - eb2))


def test_cascade_prior_with_guide_net(tmp_path):
    from facevae.cli import _load_model
    from facevae.evaluation.protocol import cascade_prior, generate
    from facevae.training.flow import load_flow_config, train_flow
    from test_stage15_ncp import _pipeline
    base, fine, bp, fp = _pipeline(tmp_path)
    weak = train_flow(load_flow_config(None, {"max_steps": 1, "batch_size": 4, "hidden": 4, "depth": 1,
                                              "output_dir": str(tmp_path / "w"), "kind": "energy",
                                              "cvae_checkpoint": str(fine), "attention": True,
                                              "base_checkpoint": str(base)})) / "flow.pt"
    model, _ = _load_model(fine)
    z, y = torch.randn(3, 512), torch.zeros(3, 2)
    plain = cascade_prior(fp, base, bp, steps=2, guidance=2.0, seed=0)
    prior = cascade_prior(fp, base, bp, steps=2, guidance=2.0, seed=0, guide=weak)
    auto = generate(model, z, y, flow=prior)
    assert auto.shape == (3, 3, 64, 64) and torch.isfinite(auto).all()
    assert (prior(z, y) - plain(z, y)).abs().max() > 1e-6  # the tiny synthetic nets move the latent only a little
    assert prior.info["guide"] == str(weak)
    # a guide net fitted on another CVAE is refused
    with pytest.raises(ValueError):
        cascade_prior(fp, base, bp, steps=2, guide=bp)
