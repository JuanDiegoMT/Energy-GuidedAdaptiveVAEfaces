"""Latent flow-matching prior: loss, sampler, guidance, EMA, CLI wiring."""
import torch

from facevae.models.flow import EMA, VelocityNet, flow_matching_loss, sample_flow, time_embedding


def test_shapes_and_condition_flag():
    net = VelocityNet(4, 2, hidden=16, depth=3)
    z, t, y = torch.randn(5, 4), torch.rand(5), torch.ones(5, 2)
    assert net(z, t, y).shape == (5, 4)
    # no y == y dropped with keep=0
    torch.testing.assert_close(net(z, t, None), net(z, t, y, torch.zeros(5)))
    assert time_embedding(t).shape == (5, 32)


def test_exact_velocity_gives_exact_transport():
    """If v = z1 - z0 is known (z1 = z0 + c), Euler with any step count maps z0 to z0 + c."""
    c = torch.tensor([1.0, -2.0, 0.5])

    class Const(torch.nn.Module):
        def forward(self, z, t, y=None, keep=None):
            return c.expand_as(z)
    z0 = torch.randn(7, 3)
    torch.testing.assert_close(sample_flow(Const(), z0, None, steps=13), z0 + c)


def test_guidance_one_equals_plain_and_w_extrapolates():
    torch.manual_seed(0)
    net = VelocityNet(3, 2, hidden=16, depth=2)
    z0, y = torch.randn(6, 3), torch.tensor([[1.0, 0.0]] * 6)
    a = sample_flow(net, z0, y, steps=5, guidance=1.0)
    b = sample_flow(net, z0, y, steps=1, guidance=1.0)
    assert not torch.allclose(a, b)
    one = sample_flow(net, z0, y, steps=1, guidance=1.0)
    zero = sample_flow(net, z0, y, steps=1, guidance=0.0)
    two = sample_flow(net, z0, y, steps=1, guidance=2.0)
    torch.testing.assert_close(two - one, one - zero)  # linear in w for one Euler step


def test_training_learns_conditional_gaussian_means():
    """z1 | y ~ N(m_y, 0.1^2 I). After training, samples per y have the right means."""
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    m = torch.tensor([[2.0, 0.0], [-2.0, 1.0]])
    net = VelocityNet(2, 2, hidden=64, depth=3)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(1500):
        k = torch.randint(0, 2, (256,), generator=g)
        y = torch.nn.functional.one_hot(k, 2).float()
        z1 = m[k] + 0.1 * torch.randn(256, 2, generator=g)
        loss = flow_matching_loss(net, z1, y, 0.1, g)
        opt.zero_grad()
        loss.backward()
        opt.step()
    for k in range(2):
        y = torch.nn.functional.one_hot(torch.full((2000,), k), 2).float()
        z = sample_flow(net, torch.randn(2000, 2, generator=g), y, steps=50)
        torch.testing.assert_close(z.mean(0), m[k], atol=0.15, rtol=0)


def test_ema_tracks_parameters():
    net = torch.nn.Linear(2, 2)
    ema = EMA(net, decay=0.5)
    w0 = net.weight.detach().clone()
    with torch.no_grad():
        net.weight.add_(1.0)
    ema.update(net)
    torch.testing.assert_close(ema.shadow["weight"], w0 + 0.5)


def test_train_flow_pipeline_and_cache_reuse(tmp_path):
    """Tiny CVAE -> EBM (writes latent cache) -> flow from that cache -> generate with flow."""
    from facevae.cli import _load_model, main
    from facevae.config import load_config
    from facevae.data.synthetic import make_synthetic_dataset
    from facevae.evaluation.protocol import generate
    from facevae.training.ebm import load_ebm_config, train_ebm
    from facevae.training.flow import load_flow, load_flow_config, train_flow
    from facevae.training.loop import train
    mp = make_synthetic_dataset(tmp_path / "d", n=16, attributes=["Smiling", "Eyeglasses"], seed=0)
    cfg = load_config(None, {"name": "c", "output_dir": str(tmp_path / "r"),
                             "data": {"manifest": str(mp), "attributes": ["Smiling", "Eyeglasses"], "batch_size": 4},
                             "model": {"latent_dim": 8, "channels": [8, 16, 32, 64], "conditional": True},
                             "train": {"max_steps": 2, "device": "cpu"}})
    ck = train(cfg) / "checkpoint.pt"
    erun = train_ebm(load_ebm_config(None, {"cvae_checkpoint": str(ck), "output_dir": str(tmp_path / "r"),
                                            "max_steps": 1, "batch_size": 8, "hidden": 16, "langevin_steps": 1}))
    fcfg = {"cvae_checkpoint": str(ck), "output_dir": str(tmp_path / "r"), "max_steps": 3, "batch_size": 8,
            "hidden": 16, "depth": 2, "log_every": 1}
    run = train_flow(load_flow_config(None, {**fcfg, "latent_cache": str(erun / "latent_cache.pt")}))
    net, meta = load_flow(run / "flow.pt")
    raw, _ = load_flow(run / "flow.pt", ema=False)
    assert meta["cvae_sha256"] and len((run / "metrics.jsonl").read_text().splitlines()) == 3
    model, _ = _load_model(ck)
    y = torch.tensor([[1.0, 0.0]] * 4)
    x = generate(model, torch.randn(4, 8), y, flow=(net, 3, 2.0))
    assert x.shape == (4, 3, 64, 64) and torch.isfinite(x).all()
    assert train_flow(load_flow_config(None, fcfg)).is_dir()  # also works without a cache
    assert main(["train-flow", "--config", "configs/flow.yaml", "--set", f"cvae_checkpoint={ck}",
                 "--set", "max_steps=1", "--set", "batch_size=4", "--set", f"output_dir={tmp_path / 'r'}",
                 "--set", "hidden=8", "--set", "depth=2"]) == 0


def test_flow_config_rejects_bad_keys():
    import pytest
    from facevae.training.flow import load_flow_config
    with pytest.raises(ValueError):
        load_flow_config(None, {"cvae_checkpoint": "x", "max_steps": 1, "bogus": 1})
    with pytest.raises(ValueError):
        load_flow_config(None, {"cvae_checkpoint": "x"})
