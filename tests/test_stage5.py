"""Stage 5A routing, 5B attribute SCM with do(), 5C MC dropout."""
import pytest
import torch

from facevae.models.routing import RoutedDecoder, gate_entropy
from facevae.models.vae import VAE, Decoder

CH = (8, 16, 32, 64)


# ---------- 5A routing ----------
def test_gates_normalised_and_shapes_batch_one():
    d = RoutedDecoder(8, CH, cond_dim=3, n_experts=3)
    out = d(torch.randn(1, 11))
    assert out.shape == (1, 3, 64, 64)
    torch.testing.assert_close(d.last_gates.sum(1), torch.ones(1))
    assert (d.last_gates >= 0).all()


def test_expert_and_gate_gradients():
    d = RoutedDecoder(8, CH, cond_dim=0, n_experts=2)
    d(torch.randn(4, 8)).sum().backward()
    assert d.gate.weight.grad.abs().sum() > 0
    assert all(e.fc.weight.grad.abs().sum() > 0 for e in d.experts)


def test_one_expert_reduces_to_plain_decoder():
    torch.manual_seed(0)
    d = RoutedDecoder(8, CH, cond_dim=2, n_experts=1)
    plain = Decoder(8, CH, cond_dim=2)
    plain.load_state_dict(d.experts[0].state_dict())
    h = torch.randn(5, 10)
    torch.testing.assert_close(d(h), plain(h))


def test_gate_entropy_bounds():
    assert gate_entropy(torch.tensor([[1.0, 0.0]])).item() == pytest.approx(0.0, abs=1e-6)
    assert gate_entropy(torch.tensor([[0.5, 0.5]])).item() == pytest.approx(torch.log(torch.tensor(2.0)).item())


def test_routed_vae_trains_through_build_model():
    from facevae.training.loop import build_model
    m = build_model({"model": {"latent_dim": 8, "channels": list(CH), "conditional": True,
                               "decoder": "routed", "n_experts": 2},
                     "data": {"attributes": ["A", "B"]}})
    assert isinstance(m.decoder, RoutedDecoder)
    out = m(torch.rand(2, 3, 64, 64), torch.ones(2, 2))
    assert out.x_mean.shape == (2, 3, 64, 64)


# ---------- 5B attribute SCM ----------
def _confounded_truth(n, seed):
    # C -> A, C -> B, A -> B ; known logistic equations
    from facevae.models.scm import BinarySCM
    scm = BinarySCM(["C", "A", "B"], {"C": [], "A": ["C"], "B": ["C", "A"]})
    scm.set_params({"C": (0.0, []), "A": (-1.5, [3.0]), "B": (-2.0, [3.0, 1.0])})
    return scm, scm.sample(n, generator=torch.Generator().manual_seed(seed))


def test_scm_do_differs_from_conditioning_and_matches_truth():
    from facevae.models.scm import BinarySCM
    truth, data = _confounded_truth(40000, 0)
    fit = BinarySCM(["C", "A", "B"], {"C": [], "A": ["C"], "B": ["C", "A"]}).fit(data, steps=600)
    g = torch.Generator().manual_seed(1)
    p_do = fit.sample(40000, do={"A": 1}, generator=g)[:, 2].mean()
    p_true = truth.sample(40000, do={"A": 1}, generator=torch.Generator().manual_seed(2))[:, 2].mean()
    p_cond = data[data[:, 1] == 1][:, 2].mean()
    assert abs(p_do - p_true) < 0.02          # intervention recovered (model correct, ~2 SE * 3)
    assert abs(p_cond - p_true) > 0.05        # naive conditioning is confounded


def test_scm_do_sets_node_and_leaves_ancestors():
    truth, _ = _confounded_truth(10, 0)
    s = truth.sample(5000, do={"A": 0}, generator=torch.Generator().manual_seed(3))
    assert s[:, 1].eq(0).all()
    assert abs(s[:, 0].mean() - 0.5) < 0.03  # C ~ Bernoulli(sigmoid(0)) unchanged by do(A)


def test_scm_rejects_cycles():
    from facevae.models.scm import BinarySCM
    with pytest.raises(ValueError, match="cycle"):
        BinarySCM(["A", "B"], {"A": ["B"], "B": ["A"]})


# ---------- 5C MC dropout ----------
def test_mc_dropout_deterministic_off_stochastic_on_and_state_unchanged():
    from facevae.evaluation.uncertainty import mc_decode
    torch.manual_seed(0)
    m = VAE(8, CH, cond_dim=2, dropout=0.2).eval()
    z, y = torch.randn(3, 8), torch.ones(3, 2)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    a, b = m.decode(z, y), m.decode(z, y)
    torch.testing.assert_close(a, b)  # eval mode: deterministic
    mean, var, samples = mc_decode(m, z, y, n=8, generator_seed=0)
    assert samples.shape == (8, 3, 3, 64, 64) and var.sum() > 0
    torch.testing.assert_close(mean, samples.mean(0))
    torch.testing.assert_close(var, samples.var(0, unbiased=False))
    assert not m.training and all(not mod.training for mod in m.modules())
    for k, v in m.state_dict().items():
        torch.testing.assert_close(v, before[k])


def test_ece_perfect_and_bad():
    from facevae.evaluation.uncertainty import expected_calibration_error
    p = torch.tensor([0.9] * 10)
    y = torch.tensor([1] * 9 + [0])
    assert expected_calibration_error(p, y, bins=10) == pytest.approx(0.0, abs=1e-6)
    assert expected_calibration_error(torch.tensor([0.9] * 10), torch.zeros(10), bins=10) == pytest.approx(0.9)


def test_scm_demo_cli(tmp_path):
    import json

    from facevae.cli import main
    from facevae.data.synthetic import make_synthetic_dataset
    mp = make_synthetic_dataset(tmp_path / "d", n=40, attributes=["Smiling", "Young"], seed=0)
    out = tmp_path / "s.json"
    assert main(["scm-demo", "--manifest", str(mp), "--attributes", "Smiling", "Young", "--edges", "Smiling:Young",
                 "--query", "Young|Smiling=1", "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert "P(Young=1 | do(Smiling=1))" in r["queries"]


def test_uncertainty_cli(tmp_path):
    import json

    from facevae.cli import main
    from facevae.config import load_config
    from facevae.data.synthetic import make_synthetic_dataset
    from facevae.training.loop import train
    names = ["Smiling", "Eyeglasses"]
    mp = make_synthetic_dataset(tmp_path / "d", n=24, attributes=names, seed=0)
    cfg = load_config(None, {"name": "u", "output_dir": str(tmp_path / "r"),
                             "data": {"manifest": str(mp), "attributes": names, "batch_size": 4},
                             "model": {"latent_dim": 8, "channels": [8, 16, 32, 64], "conditional": True,
                                       "dropout": 0.2},
                             "train": {"max_steps": 2, "device": "cpu"}})
    ck = train(cfg) / "checkpoint.pt"
    assert main(["train-classifier", "--manifest", str(mp), "--attributes", *names, "--out", str(tmp_path / "c"),
                 "--steps", "2"]) == 0
    out = tmp_path / "u.json"
    assert main(["uncertainty", str(ck), "--classifier", str(tmp_path / "c/classifier.pt"), "--n", "4", "--mc", "3",
                 "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["model_std_per_pixel_fixed_z_y"] > 0 and set(r["classifier_ece_val"]) == set(names)
