"""Bounded training, checkpoint resume, and the tiny CLI journey."""
import json

import pytest
import torch

from facevae.cli import main
from facevae.config import load_config
from facevae.data.synthetic import make_synthetic_dataset
from facevae.training.checkpoint import load_checkpoint
from facevae.training.loop import train


def _cfg(tmp_path, steps, **train_over):
    mpath = make_synthetic_dataset(tmp_path / "data", n=16, attributes=["Smiling"], seed=0)
    over = {
        "name": "t", "output_dir": str(tmp_path / "runs"),
        "data": {"manifest": str(mpath), "attributes": ["Smiling"], "batch_size": 4},
        "model": {"latent_dim": 8, "channels": [8, 16, 32, 64]},
        "train": {"max_steps": steps, "seed": 0, "device": "cpu", "log_every": 1, "ckpt_every": 1000, **train_over},
    }
    return load_config(None, over)


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError, match="bogus"):
        load_config(None, {"name": "x", "data": {"manifest": "m", "bogus": 1}, "train": {"max_steps": 1}})


def test_resume_matches_uninterrupted_run(tmp_path):
    full = train(_cfg(tmp_path / "a", 6))
    half = train(_cfg(tmp_path / "b", 3))
    resumed = train(_cfg(tmp_path / "b", 6), resume=half / "checkpoint.pt")
    a = load_checkpoint(full / "checkpoint.pt")
    b = load_checkpoint(resumed / "checkpoint.pt")
    assert a["global_step"] == b["global_step"] == 6
    for k, v in a["model"].items():
        torch.testing.assert_close(v, b["model"][k], msg=k)


def test_tiny_subset_reconstruction_improves(tmp_path):
    run = train(_cfg(tmp_path, 120, lr=2e-3))
    lines = [json.loads(s) for s in (run / "metrics.jsonl").read_text().splitlines()]
    train_mse = [r["mse_pixel"] for r in lines if r["kind"] == "train"]
    assert all(torch.isfinite(torch.tensor(train_mse)))
    assert sum(train_mse[-10:]) / 10 < 0.7 * sum(train_mse[:5]) / 5


def test_cli_journey(tmp_path):
    data = tmp_path / "data"
    assert main(["make-synthetic", "--out", str(data), "--n", "16"]) == 0
    assert main(["validate-manifest", str(data / "manifest.csv")]) == 0
    base = ["--set", f"data.manifest={data / 'manifest.csv'}", "--set", f"output_dir={tmp_path / 'runs'}"]
    assert main(["train", "--config", "configs/smoke_synthetic.yaml", *base, "--set", "train.max_steps=2"]) == 0
    run = next((tmp_path / "runs").iterdir())
    ck = run / "checkpoint.pt"
    assert main(["train", "--config", "configs/smoke_synthetic.yaml", *base,
                 "--set", "train.max_steps=4", "--resume", str(ck)]) == 0
    assert main(["sample", str(ck), "--n", "8", "--out", str(tmp_path / "s.png")]) == 0
    assert (tmp_path / "s.png").stat().st_size > 0
    assert main(["reconstruct", str(ck), "--split", "val", "--out", str(tmp_path / "r.png")]) == 0
    metrics = json.loads((tmp_path / "r.json").read_text())
    assert metrics["mse_pixel_posterior_mean"] >= 0
