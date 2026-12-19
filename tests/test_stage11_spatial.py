"""Spatial latent (C x G x G grid, stored flat): CVAE, conv energy, full pipeline."""
import pytest
import torch


def _vae(**kw):
    from facevae.training.loop import build_model
    m = {"latent_dim": 4 * 64, "channels": [8, 8, 16, 16], "conditional": True, "latent_grid": 8, **kw}
    return build_model({"model": m, "data": {"attributes": ["a", "b"]}})


def test_spatial_vae_shapes_and_condition():
    torch.manual_seed(0)
    v = _vae()
    x, y = torch.rand(2, 3, 64, 64), torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    out = v(x, y)
    assert out.x_mean.shape == x.shape and out.mu.shape == (2, 256) and out.logvar.shape == (2, 256)
    assert 0 <= out.x_mean.min() and out.x_mean.max() <= 1
    assert not torch.allclose(v.decode(out.mu, y), v.decode(out.mu, 1 - y))
    out.x_mean.sum().backward()
    assert all(p.grad is not None for p in v.parameters() if p.requires_grad)


def test_latent_is_spatial():
    """A change in one cell acts mostly near it. GroupNorm statistics are global, so far pixels may change a little."""
    torch.manual_seed(0)
    v = _vae()
    z, y = torch.zeros(1, 4, 8, 8), torch.zeros(1, 2)
    z2 = z.clone()
    z2[:, :, 0, 0] = 5.0
    d = (v.decode(z2.flatten(1), y) - v.decode(z.flatten(1), y)).abs().sum(1)[0]
    assert d[:16, :16].sum() > 0 and d[:16, :16].sum() > 2 * d[-16:, -16:].sum()


def test_config_rejects_bad_grid():
    from facevae.config import load_config
    base = {"train": {"max_steps": 1}}
    with pytest.raises(ValueError):
        load_config(None, {**base, "model": {"latent_grid": 8, "latent_dim": 100}})  # not divisible by 64
    with pytest.raises(ValueError):
        load_config(None, {**base, "model": {"latent_grid": 7, "latent_dim": 49}})
    load_config(None, {**base, "model": {"latent_grid": 8, "latent_dim": 256}})


def test_conv_energy_drift_is_gradient_and_grid_is_global():
    from facevae.models.multiscale_energy import MultiscaleEnergy, denoising_loss, potential
    torch.manual_seed(0)
    net = MultiscaleEnergy(2 * 64, 2, hidden=16, depth=2, grid=8)
    for p in net.parameters():  # leave the zero init of the output layer
        p.data.add_(0.02 * torch.randn_like(p))
    z, y, th = torch.randn(2, 128), torch.tensor([[1.0, 0.0]] * 2), torch.tensor(0.7)
    _, v = potential(net, z, y, th, 3.0)
    d, h = torch.randn(2, 128), 1e-2
    up, _ = potential(net, z + h * d, y, th, 3.0)
    um, _ = potential(net, z - h * d, y, th, 3.0)
    num = (up - um) / (2 * h)
    torch.testing.assert_close(num, ((z + v * th.cos() / th.sin()) * d).sum(1), rtol=2e-2, atol=2e-2)
    f = net.f(z, torch.full((2,), 0.5), y)
    z2 = z.clone().view(2, 2, 8, 8)
    z2[:, :, 0, 0] += 3
    far = (net.f(z2.flatten(1), torch.full((2,), 0.5), y) - f).view(2, 2, 8, 8)[:, :, -1, -1]
    assert far.abs().max() > 1e-6  # opposite corners interact (needed for coherent faces)
    denoising_loss(net, z, y, 0.1).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


@pytest.mark.parametrize("kind,grid,dim", [("energy", 8, 128), ("velocity", 8, 128), ("energy", 16, 512)])
def test_pipeline(tmp_path, kind, grid, dim):
    from facevae.cli import _load_model
    from facevae.config import load_config
    from facevae.data.synthetic import make_synthetic_dataset
    from facevae.evaluation.protocol import generate, multiscale_prior
    from facevae.training.flow import load_flow, load_flow_config, train_flow
    from facevae.training.loop import train
    from facevae.training.multiscale_ebm import load_multiscale
    mp = make_synthetic_dataset(tmp_path / "d", n=16, attributes=["Smiling", "Eyeglasses"], seed=0)
    ck = train(load_config(None, {
        "name": "c", "output_dir": str(tmp_path / "r"),
        "data": {"manifest": str(mp), "attributes": ["Smiling", "Eyeglasses"], "batch_size": 4},
        "model": {"latent_dim": dim, "channels": [8, 8, 16, 16], "conditional": True, "latent_grid": grid},
        "train": {"max_steps": 2, "device": "cpu"}})) / "checkpoint.pt"
    run = train_flow(load_flow_config(None, {"cvae_checkpoint": str(ck), "kind": kind, "max_steps": 2, "batch_size": 4,
                                             "hidden": 8, "depth": 1, "output_dir": str(tmp_path / "r")}))
    model, _ = _load_model(ck)
    if kind == "energy":
        prior = multiscale_prior(load_multiscale(run / "flow.pt")[0], steps=2, guidance=2.0)
    else:
        prior = (load_flow(run / "flow.pt")[0], 2, 2.0)
    x = generate(model, torch.randn(3, dim), torch.zeros(3, 2), flow=prior)
    assert x.shape == (3, 3, 64, 64) and torch.isfinite(x).all()


def test_attention_mixes_cells_and_supports_second_derivatives():
    from facevae.models.flow import make_field
    from facevae.models.multiscale_energy import MultiscaleEnergy, denoising_loss
    torch.manual_seed(0)
    f = make_field(512, 2, 16, 1, 16, attn=True)
    assert "attn.0.qkv.weight" in dict(f.named_parameters())
    assert "attn.0.qkv.weight" not in dict(make_field(512, 2, 16, 1, 16).named_parameters())  # old files still load
    net = MultiscaleEnergy(512, 2, hidden=16, depth=1, grid=16, attn=True)
    for p in net.parameters():
        p.data.add_(0.02 * torch.randn_like(p))
    denoising_loss(net, torch.randn(3, 512), torch.zeros(3, 2), 0.1, shift=3.0).backward()
    g = dict(net.named_parameters())["f.attn.0.qkv.weight"].grad
    assert torch.isfinite(g).all() and g.abs().sum() > 0


def test_noise_shift():
    from facevae.models.flow import shift_noise
    n = torch.linspace(0, 1, 11)
    torch.testing.assert_close(shift_noise(n, 1.0), n)
    s = shift_noise(n, 3.0)
    assert s[0] == 0 and s[-1] == 1 and (s[1:-1] > n[1:-1]).all()  # more weight on high noise
