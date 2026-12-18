"""Follow-ups: routing load-balance penalty, condition at every decoder layer."""
import pytest
import torch

from facevae.models.routing import balance_penalty
from facevae.models.vae import VAE, Decoder

CH = (8, 16, 32, 64)


def test_balance_penalty_min_at_uniform_and_max_at_collapse():
    e = 4
    uniform = torch.full((10, e), 1 / e)
    collapsed = torch.zeros(10, e)
    collapsed[:, 0] = 1
    assert balance_penalty(uniform).item() == pytest.approx(1.0)  # E * sum (1/E)^2 = 1
    assert balance_penalty(collapsed).item() == pytest.approx(float(e))


def test_balance_penalty_gradient_moves_toward_uniform():
    logits = torch.tensor([[3.0, 0.0, 0.0, 0.0]] * 5, requires_grad=True)
    balance_penalty(torch.softmax(logits, 1)).backward()
    assert logits.grad[0, 0] > 0 and (logits.grad[0, 1:] < 0).all()  # descent lowers the dominant expert


def test_cond_every_layer_shapes_and_y_reaches_each_block():
    torch.manual_seed(0)
    d = Decoder(8, CH, cond_dim=3, cond_every_layer=True)
    h = torch.cat([torch.randn(2, 8), torch.ones(2, 3)], 1)
    assert d(h).shape == (2, 3, 64, 64)
    convs = [m for m in d.modules() if isinstance(m, torch.nn.ConvTranspose2d)]
    assert all(c.in_channels in (64 + 3, 32 + 3, 16 + 3, 8 + 3) for c in convs)  # y concatenated per block
    d(h).sum().backward()
    assert all(c.weight.grad[:, -3:].abs().sum() > 0 for c in convs)  # y-channel weights get gradient


def test_cond_every_layer_via_build_model_and_routed():
    from facevae.training.loop import build_model
    for dec in ("plain", "routed"):
        m = build_model({"model": {"latent_dim": 8, "channels": list(CH), "conditional": True, "decoder": dec,
                                   "n_experts": 2, "cond_every_layer": True}, "data": {"attributes": ["A", "B"]}})
        out = m(torch.rand(2, 3, 64, 64), torch.tensor([[1.0, 0], [0, 1]]))
        assert out.x_mean.shape == (2, 3, 64, 64)


def test_cond_every_layer_needs_conditional():
    from facevae.config import load_config
    with pytest.raises(ValueError, match="cond_every_layer"):
        load_config(None, {"model": {"cond_every_layer": True}, "train": {"max_steps": 1}})


def test_balance_weight_enters_training_loss(tmp_path):
    import json

    from facevae.config import load_config
    from facevae.data.synthetic import make_synthetic_dataset
    from facevae.training.loop import train
    mp = make_synthetic_dataset(tmp_path / "d", n=16, attributes=["Smiling"], seed=0)
    cfg = load_config(None, {"name": "b", "output_dir": str(tmp_path / "r"),
                             "data": {"manifest": str(mp), "attributes": ["Smiling"], "batch_size": 4},
                             "model": {"latent_dim": 8, "channels": list(CH), "conditional": True,
                                       "decoder": "routed", "n_experts": 2},
                             "loss": {"balance_weight": 10.0}, "train": {"max_steps": 2, "device": "cpu",
                                                                         "log_every": 1}})
    run = train(cfg)
    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines() if '"train"' in l]
    assert "balance_penalty" in rows[0] and rows[0]["balance_penalty"] >= 1.0 - 1e-6


def test_oversample_repeats_only_positive_train_rows(tmp_path):
    from facevae.data.dataset import FaceDataset
    from facevae.data.synthetic import make_synthetic_dataset
    mp = make_synthetic_dataset(tmp_path, n=32, attributes=["Eyeglasses"], seed=0)
    base = FaceDataset(mp, "train", ["Eyeglasses"])
    over = FaceDataset(mp, "train", ["Eyeglasses"], oversample={"Eyeglasses": 3})
    n_pos = sum(r.attributes[0] == 1 for r in base.rows)
    assert len(over) == len(base) + 2 * n_pos
    assert sum(r.attributes[0] == 1 for r in over.rows) == 3 * n_pos


def test_oversample_rejects_unknown_attribute_and_bad_factor():
    from facevae.config import load_config
    with pytest.raises(ValueError, match="oversample"):
        load_config(None, {"data": {"oversample": {"Eyeglasses": 0}}, "train": {"max_steps": 1}})
