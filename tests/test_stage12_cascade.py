"""Two-level latent model: coarse vector latent -> coarse image -> spatial latent given the coarse image."""
import pytest
import torch


def _cfg(tmp_path, mp, name, model):
    from facevae.config import load_config
    return load_config(None, {"name": name, "output_dir": str(tmp_path / "r"),
                              "data": {"manifest": str(mp), "attributes": ["Smiling", "Eyeglasses"], "batch_size": 4},
                              "model": {"conditional": True, "channels": [8, 8, 16, 16], **model},
                              "train": {"max_steps": 2, "device": "cpu"}})


def test_context_changes_output_and_is_required():
    from facevae.models.flow import make_field
    from facevae.models.multiscale_energy import MultiscaleEnergy, WithContext, potential
    torch.manual_seed(0)
    f = make_field(512, 2, 16, 1, 16, attn=True, context=True)
    for p in f.parameters():
        p.data.add_(0.02 * torch.randn_like(p))
    z, t, y, c = torch.randn(2, 512), torch.rand(2), torch.zeros(2, 2), torch.rand(2, 3, 64, 64)
    assert not torch.allclose(f(z, t, y, None, c), f(z, t, y, None, 1 - c))
    with pytest.raises(ValueError):
        f(z, t, y)
    e = MultiscaleEnergy(512, 2, 16, 1, 16, True, True)
    u, v = potential(WithContext(e, c), z, y, torch.tensor(0.5), 2.0)  # guidance on y keeps the coarse image
    assert u.shape == (2,) and v.shape == z.shape


@pytest.mark.parametrize("kind", ["energy", "velocity"])
def test_cascade_pipeline(tmp_path, kind):
    from facevae.cli import _load_model
    from facevae.data.synthetic import make_synthetic_dataset
    from facevae.evaluation.protocol import cascade_prior, generate
    from facevae.training.flow import load_flow_config, train_flow
    from facevae.training.loop import train
    mp = make_synthetic_dataset(tmp_path / "d", n=16, attributes=["Smiling", "Eyeglasses"], seed=0)
    base = train(_cfg(tmp_path, mp, "base", {"latent_dim": 8})) / "checkpoint.pt"
    fine = train(_cfg(tmp_path, mp, "fine", {"latent_dim": 512, "latent_grid": 16})) / "checkpoint.pt"
    common = {"max_steps": 2, "batch_size": 4, "hidden": 8, "depth": 1, "output_dir": str(tmp_path / "r")}
    bp = train_flow(load_flow_config(None, {**common, "kind": "energy", "cvae_checkpoint": str(base)})) / "flow.pt"
    fp = train_flow(load_flow_config(None, {**common, "kind": kind, "cvae_checkpoint": str(fine), "attention": True,
                                            "base_checkpoint": str(base)})) / "flow.pt"
    model, _ = _load_model(fine)
    prior = cascade_prior(fp, base, bp, steps=2, guidance=2.0, base_guidance=3.0, seed=0)
    z, y = torch.randn(3, 512), torch.zeros(3, 2)
    a, b = generate(model, z, y, flow=prior), generate(model, z, y, flow=prior)
    assert a.shape == (3, 3, 64, 64) and torch.isfinite(a).all()
    torch.testing.assert_close(a, b)
    with pytest.raises(ValueError):
        cascade_prior(fp, fine, bp, steps=2)  # wrong coarse model


def test_small_batches_bound_ram_and_keep_the_samples(tmp_path, monkeypatch):
    """Guidance != 1 keeps two gradient graphs per batch: batches of 500 used > 5 GB and the kernel killed the run."""
    from facevae.cli import _load_model
    from facevae.data.synthetic import make_synthetic_dataset
    from facevae.evaluation import protocol
    from facevae.models import multiscale_energy as me
    from facevae.training.flow import load_flow_config, train_flow
    from facevae.training.loop import train
    assert protocol.BATCH <= 125
    mp = make_synthetic_dataset(tmp_path / "d", n=16, attributes=["Smiling", "Eyeglasses"], seed=0)
    base = train(_cfg(tmp_path, mp, "base", {"latent_dim": 8})) / "checkpoint.pt"
    fine = train(_cfg(tmp_path, mp, "fine", {"latent_dim": 512, "latent_grid": 16})) / "checkpoint.pt"
    common = {"max_steps": 2, "batch_size": 4, "hidden": 8, "depth": 1, "output_dir": str(tmp_path / "r"), "kind": "energy"}
    bp = train_flow(load_flow_config(None, {**common, "cvae_checkpoint": str(base)})) / "flow.pt"
    fp = train_flow(load_flow_config(None, {**common, "cvae_checkpoint": str(fine), "base_checkpoint": str(base)})) / "flow.pt"
    model, _ = _load_model(fine)
    z, y = torch.randn(5, 512), torch.zeros(5, 2)
    prior = protocol.cascade_prior(fp, base, bp, steps=2, guidance=2.0)
    whole = protocol.generate(model, z, y, flow=prior)
    sizes, call = [], me.WithContext.__call__
    monkeypatch.setattr(me.WithContext, "__call__", lambda s, q, *a, **k: sizes.append(len(q)) or call(s, q, *a, **k))
    monkeypatch.setattr(protocol, "BATCH", 2)
    torch.testing.assert_close(protocol.generate(model, z, y, flow=prior), whole)
    assert max(sizes) == 2
