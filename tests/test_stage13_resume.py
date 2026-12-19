"""An interrupted prior run continues from resume.pt and ends with exactly the same weights."""
import pytest
import torch


def test_resume_is_exact(tmp_path, monkeypatch):
    from facevae.config import load_config
    from facevae.data.synthetic import make_synthetic_dataset
    from facevae.training import flow as F
    from facevae.training.loop import train
    mp = make_synthetic_dataset(tmp_path / "d", n=16, attributes=["Smiling"], seed=0)
    ck = train(load_config(None, {"name": "c", "output_dir": str(tmp_path / "r"),
                                  "data": {"manifest": str(mp), "attributes": ["Smiling"], "batch_size": 4},
                                  "model": {"latent_dim": 8, "channels": [8, 8, 8, 8], "conditional": True},
                                  "train": {"max_steps": 1, "device": "cpu"}})) / "checkpoint.pt"
    cfg = {"cvae_checkpoint": str(ck), "kind": "energy", "max_steps": 6, "batch_size": 4, "hidden": 8, "depth": 2,
           "output_dir": str(tmp_path / "r"), "ckpt_every": 2}
    full = torch.load(F.train_flow(F.load_flow_config(None, {**cfg, "name": "full"})) / "flow.pt", weights_only=True)
    real, calls = F.EMA.update, []

    def crash(self, net):
        calls.append(1)
        if len(calls) == 5:
            raise KeyboardInterrupt
        real(self, net)
    monkeypatch.setattr(F.EMA, "update", crash)
    with pytest.raises(KeyboardInterrupt):
        F.train_flow(F.load_flow_config(None, {**cfg, "name": "cut"}))
    monkeypatch.setattr(F.EMA, "update", real)
    state = next((tmp_path / "r").glob("cut-*/resume.pt"))
    with pytest.raises(ValueError):
        F.train_flow(F.load_flow_config(None, {**cfg, "name": "cut", "lr": 0.5, "resume": str(state)}))
    run = F.train_flow(F.load_flow_config(None, {**cfg, "name": "cut", "resume": str(state)}))
    assert run == state.parent and not state.exists()  # same folder; the state file is removed at the end
    cut = torch.load(run / "flow.pt", weights_only=True)
    for key in ("velocity", "velocity_raw"):
        for k, v in full[key].items():
            torch.testing.assert_close(v, cut[key][k], rtol=0, atol=0)
