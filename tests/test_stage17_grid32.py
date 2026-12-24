"""Third latent level: a 32 x 32 grid. The CVAE keeps one strided conv; the prior net folds 32 x 32 to 8 x 8
(4 x 4 patches), so it costs about the same as the 16 x 16 one (folded 2 x 2)."""
import torch


def test_grid32_cvae_and_config():
    from facevae.config import load_config
    from facevae.training.loop import build_model
    load_config(None, {"train": {"max_steps": 1}, "model": {"latent_grid": 32, "latent_dim": 2048}})
    torch.manual_seed(0)
    v = build_model({"model": {"latent_dim": 2 * 32 * 32, "channels": [8, 8, 16, 16], "conditional": True,
                               "latent_grid": 32}, "data": {"attributes": ["a", "b"]}})
    x, y = torch.rand(2, 3, 64, 64), torch.zeros(2, 2)
    out = v(x, y)
    assert out.mu.shape == (2, 2048) and out.x_mean.shape == x.shape


def test_grid32_prior_folds_to_8x8_and_takes_context():
    from facevae.models.multiscale_energy import MultiscaleEnergy, WithContext, potential
    from facevae.models.spatial import SpatialVelocity
    assert SpatialVelocity(1024, 2, 8, 1, 16).g == 8  # 16 x 16 unchanged (saved nets still load)
    f = SpatialVelocity(2048, 2, 8, 1, 32, context=True)
    assert f.g == 8 and f.fold == 4
    torch.manual_seed(0)
    e = MultiscaleEnergy(2048, 2, 8, 1, 32, True, True)
    for p in e.parameters():
        p.data.add_(0.02 * torch.randn_like(p))
    z, y, c = torch.randn(2, 2048), torch.zeros(2, 2), torch.rand(2, 3, 64, 64)
    u, v = potential(WithContext(e, c), z, y, torch.tensor(0.5), 2.0)
    assert u.shape == (2,) and v.shape == z.shape and torch.isfinite(v).all()


def test_three_level_prior(tmp_path):
    """Level 3 (32 x 32 latent) is drawn given the level-2 image; level 2 is the two-level prior used as base."""
    import pytest
    from facevae.cli import _load_model
    from facevae.evaluation.protocol import cascade_prior, generate
    from facevae.training.flow import load_flow_config, train_flow
    from facevae.training.loop import train
    from test_stage12_cascade import _cfg
    from test_stage15_ncp import _pipeline
    base, fine, bp, fp = _pipeline(tmp_path)
    mp = tmp_path / "d" / "manifest.csv"
    top = train(_cfg(tmp_path, mp, "top", {"latent_dim": 2048, "latent_grid": 32})) / "checkpoint.pt"
    tp = train_flow(load_flow_config(None, {"max_steps": 2, "batch_size": 4, "hidden": 8, "depth": 1,
                                            "output_dir": str(tmp_path / "r"), "kind": "energy", "attention": True,
                                            "cvae_checkpoint": str(top), "base_checkpoint": str(fine)})) / "flow.pt"
    mid = cascade_prior(fp, base, bp, steps=2, guidance=2.0, seed=1)
    prior = cascade_prior(tp, fine, None, steps=2, guidance=2.0, seed=0, base_flow=mid)
    model, _ = _load_model(top)
    z, y = torch.randn(3, 2048), torch.zeros(3, 2)
    a, b = generate(model, z, y, flow=prior), generate(model, z, y, flow=prior)
    assert a.shape == (3, 3, 64, 64) and torch.isfinite(a).all()
    torch.testing.assert_close(a, b)
    assert prior.coarse.shape == (3, 3, 64, 64)  # the level-2 image
    with pytest.raises(ValueError):  # the base prior must belong to the base checkpoint
        cascade_prior(tp, fine, None, steps=2, base_flow=cascade_prior(tp, fine, None, steps=2, base_flow=mid))
