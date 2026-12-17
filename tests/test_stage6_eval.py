"""Stage 6: attribute classifier, metrics, FID math (feature extractor mocked in fast tests)."""
import numpy as np
import pytest
import torch

from facevae.evaluation.classifier import AttrClassifier, attribute_metrics
from facevae.evaluation.fid import fid_from_features


def test_classifier_shapes_and_dropout_flag():
    c = AttrClassifier(3, dropout=0.3)
    assert c(torch.rand(2, 3, 64, 64)).shape == (2, 3)
    assert any(isinstance(m, torch.nn.Dropout) for m in c.modules())


def test_attribute_metrics_known_values():
    y = torch.tensor([[1, 0], [1, 1], [0, 1], [0, 0]]).float()
    p = torch.tensor([[0.9, 0.2], [0.8, 0.4], [0.3, 0.9], [0.6, 0.1]])
    m = attribute_metrics(p, y, ["A", "B"])
    assert m["A"]["accuracy"] == pytest.approx(0.75)
    assert m["A"]["balanced_accuracy"] == pytest.approx(0.75)  # TPR 1, TNR 0.5
    assert m["B"]["accuracy"] == pytest.approx(0.75)
    assert m["joint_accuracy"] == pytest.approx(0.5)


def test_fid_zero_for_same_features_and_positive_for_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(500, 8))
    assert fid_from_features(a, a) == pytest.approx(0.0, abs=1e-6)
    # Gaussian with identical covariance: FID = ||mu1 - mu2||^2 (in expectation for large n)
    b = a + 2.0
    assert fid_from_features(a, b) == pytest.approx(8 * 4.0, rel=1e-6)


def test_evaluate_pipeline_with_mocked_inception(tmp_path, monkeypatch):
    """Integration: real models and data code; only the InceptionV3 boundary is mocked (no download)."""
    import json

    from facevae.cli import main
    from facevae.config import load_config
    from facevae.data.synthetic import make_synthetic_dataset
    from facevae.evaluation import protocol
    from facevae.training.loop import train
    monkeypatch.chdir(tmp_path)  # eval cache goes to tmp, not the repo
    monkeypatch.setattr(protocol, "inception_features", lambda x: x.flatten(1)[:, :16].double().numpy())
    names = ["Smiling", "Eyeglasses"]
    mp = make_synthetic_dataset(tmp_path / "d", n=48, attributes=names, seed=0)
    cfg = load_config(None, {"name": "c", "output_dir": str(tmp_path / "r"),
                             "data": {"manifest": str(mp), "attributes": names, "batch_size": 4},
                             "model": {"latent_dim": 8, "channels": [8, 16, 32, 64], "conditional": True},
                             "train": {"max_steps": 2, "device": "cpu"}})
    ck = train(cfg) / "checkpoint.pt"
    assert main(["train-classifier", "--manifest", str(mp), "--attributes", *names, "--out", str(tmp_path / "clf"),
                 "--steps", "2"]) == 0
    out = tmp_path / "e.json"
    assert main(["evaluate", str(ck), "--classifier", str(tmp_path / "clf/classifier.pt"), "--n", "40",
                 "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert np.isfinite(r["fid"]) and set(r["flip_sweeps"]) == set(names)


def test_classifier_learns_synthetic_attribute(tmp_path):
    """Regression: the first classifier (no BatchNorm) collapsed to a constant output on real data."""
    from facevae.data.dataset import FaceDataset
    from facevae.data.synthetic import make_synthetic_dataset
    from facevae.evaluation.classifier import _stack, predict
    torch.manual_seed(0)
    mp = make_synthetic_dataset(tmp_path, n=64, attributes=["Eyeglasses"], seed=0)
    x, y = _stack(FaceDataset(mp, "train", ["Eyeglasses"], cache=True))
    x = x.float() / 255
    m = AttrClassifier(1, width=8)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(60):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    acc = attribute_metrics(predict(m, x), y, ["Eyeglasses"])["Eyeglasses"]["balanced_accuracy"]
    assert acc > 0.8
