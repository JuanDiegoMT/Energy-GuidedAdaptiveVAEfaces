"""NCP-style energy corrector for the detail level: a critic tells real spatial latents from prior samples,
and sampling-importance-resampling (SIR) over K candidates keeps the ones the critic prefers."""
import pytest
import torch


def test_critic_energy_depends_on_latent_context_and_labels():
    from facevae.models.ncp import LatentCritic
    torch.manual_seed(0)
    c = LatentCritic(512, 16, cond_dim=2, width=8)
    z, ctx, y = torch.randn(3, 512), torch.rand(3, 3, 64, 64), torch.zeros(3, 2)
    e = c(z, ctx, y)
    assert e.shape == (3,) and torch.isfinite(e).all()
    assert not torch.allclose(e, c(z, 1 - ctx, y))
    assert not torch.allclose(e, c(z, ctx, 1 - y))
    # the context may be given full size or already pooled to the latent grid: same energy
    torch.testing.assert_close(e, c(z, torch.nn.functional.avg_pool2d(ctx, 4), y))


def test_sir_select_follows_the_energy():
    from facevae.models.ncp import sir_select
    g = torch.Generator().manual_seed(0)
    e = torch.tensor([[0.0, 50.0], [50.0, 0.0], [50.0, 50.0]])  # [K=3 candidates, n=2 rows]
    assert sir_select(e, g).tolist() == [0, 1]
    # equal energies: every candidate can be drawn, roughly uniformly
    idx = sir_select(torch.zeros(4, 4000), torch.Generator().manual_seed(1))
    counts = torch.bincount(idx, minlength=4).float() / 4000
    assert (counts - 0.25).abs().max() < 0.03


def _pipeline(tmp_path):
    from facevae.data.synthetic import make_synthetic_dataset
    from facevae.training.flow import load_flow_config, train_flow
    from facevae.training.loop import train
    from test_stage12_cascade import _cfg
    mp = make_synthetic_dataset(tmp_path / "d", n=16, attributes=["Smiling", "Eyeglasses"], seed=0)
    base = train(_cfg(tmp_path, mp, "base", {"latent_dim": 8})) / "checkpoint.pt"
    fine = train(_cfg(tmp_path, mp, "fine", {"latent_dim": 512, "latent_grid": 16})) / "checkpoint.pt"
    common = {"max_steps": 2, "batch_size": 4, "hidden": 8, "depth": 1, "output_dir": str(tmp_path / "r")}
    bp = train_flow(load_flow_config(None, {**common, "kind": "energy", "cvae_checkpoint": str(base)})) / "flow.pt"
    fp = train_flow(load_flow_config(None, {**common, "kind": "energy", "cvae_checkpoint": str(fine),
                                            "attention": True, "base_checkpoint": str(base)})) / "flow.pt"
    return base, fine, bp, fp


def test_ncp_training_and_sir_sampling(tmp_path):
    from facevae.cli import _load_model
    from facevae.evaluation.protocol import cascade_prior, generate
    from facevae.training.ncp import NCPConfig, load_critic, train_ncp
    base, fine, bp, fp = _pipeline(tmp_path)
    run = train_ncp(NCPConfig(str(fine), str(base), str(bp), str(fp), n_negatives=8, steps=3, batch_size=4,
                              flow_steps=2, width=8, output_dir=str(tmp_path / "r")))
    critic, meta = load_critic(run / "critic.pt")
    assert meta["n_positives"] == 12 and meta["n_negatives"] == 8  # 12 of the 16 synthetic faces are in train
    log = [line for line in (run / "metrics.jsonl").read_text().splitlines() if line]
    assert '"heldout_acc"' in log[-1]
    model, _ = _load_model(fine)
    z, y = torch.randn(3, 512), torch.zeros(3, 2)
    plain = generate(model, z, y, flow=cascade_prior(fp, base, bp, steps=2, seed=0))
    one = generate(model, z, y, flow=cascade_prior(fp, base, bp, steps=2, seed=0, critic=run / "critic.pt",
                                                   candidates=1))
    torch.testing.assert_close(one, plain)  # one candidate = no resampling
    prior = cascade_prior(fp, base, bp, steps=2, seed=0, critic=run / "critic.pt", candidates=4)
    a, b = generate(model, z, y, flow=prior), generate(model, z, y, flow=prior)
    assert a.shape == (3, 3, 64, 64) and torch.isfinite(a).all()
    torch.testing.assert_close(a, b)  # fixed seeds: same candidates, same choice
    assert prior.coarse.shape == (3, 3, 64, 64) and 1.0 <= prior.info["sir_ess"] <= 4.0
    with pytest.raises(ValueError):
        cascade_prior(fp, base, bp, steps=2, critic=run / "critic.pt", candidates=0)
