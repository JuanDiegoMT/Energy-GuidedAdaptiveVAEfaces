"""Perceptual decoder fine-tune. A small random conv net stands in for VGG16 (no download in tests)."""
import pytest
import torch
from torch import nn


def _tiny_features():
    torch.manual_seed(0)
    return [nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU()),
            nn.Sequential(nn.MaxPool2d(2), nn.Conv2d(4, 8, 3, padding=1), nn.ReLU())]


def test_perceptual_zero_for_equal_positive_for_blur_and_frozen():
    from facevae.perceptual import PerceptualLoss
    p = PerceptualLoss(_tiny_features())
    x = torch.rand(3, 3, 16, 16)
    d = p(x, x)
    assert d.shape == (3,)
    torch.testing.assert_close(d, torch.zeros(3))
    blur = nn.functional.avg_pool2d(x, 3, 1, 1).requires_grad_(True)
    loss = p(x, blur)
    assert (loss > 0).all()
    loss.sum().backward()
    assert blur.grad.abs().sum() > 0  # gradient reaches the image
    assert all(not q.requires_grad for q in p.parameters())  # feature net frozen


def test_high_frequency_energy_orders_sharp_above_blurred():
    from facevae.evaluation.diagnostics import high_frequency_energy
    x = torch.rand(4, 3, 32, 32)
    assert high_frequency_energy(x) > 2 * high_frequency_energy(nn.functional.avg_pool2d(x, 3, 1, 1))
    assert high_frequency_energy(torch.full((2, 3, 8, 8), 0.5)) == pytest.approx(0.0, abs=1e-10)


def _small_cvae(tmp_path):
    from facevae.config import load_config
    from facevae.data.synthetic import make_synthetic_dataset
    from facevae.training.loop import train
    mp = make_synthetic_dataset(tmp_path / "d", n=16, attributes=["Smiling", "Eyeglasses"], seed=0)
    return train(load_config(None, {
        "name": "c", "output_dir": str(tmp_path / "r"),
        "data": {"manifest": str(mp), "attributes": ["Smiling", "Eyeglasses"], "batch_size": 4},
        "model": {"latent_dim": 8, "channels": [8, 16, 32, 64], "conditional": True},
        "train": {"max_steps": 2, "device": "cpu"}})) / "checkpoint.pt"


def test_finetune_changes_decoder_only_and_flow_stays_valid(tmp_path):
    from facevae.cli import _load_model
    from facevae.evaluation.protocol import check_flow_matches
    from facevae.training.decoder_finetune import FinetuneConfig, finetune_decoder
    from facevae.training.ebm import file_sha256
    ck = _small_cvae(tmp_path)
    run = finetune_decoder(FinetuneConfig(cvae_checkpoint=str(ck), output_dir=str(tmp_path / "r"), max_steps=3,
                                          batch_size=4, perceptual_weight=10.0, log_every=1),
                           features=_tiny_features())
    (old, _), (new, meta) = _load_model(ck), _load_model(run / "checkpoint.pt")
    for k, v in old.encoder.state_dict().items():
        torch.testing.assert_close(v, new.encoder.state_dict()[k], rtol=0, atol=0)
    assert any(not torch.equal(v, new.decoder.state_dict()[k]) for k, v in old.decoder.state_dict().items())
    parent = file_sha256(ck)
    assert meta["extra"]["latent_parent_sha256"] == parent
    check_flow_matches({"cvae_sha256": parent}, run / "checkpoint.pt", meta)  # same latent space: accepted
    check_flow_matches({"cvae_sha256": parent}, ck, _load_model(ck)[1])
    with pytest.raises(ValueError):
        check_flow_matches({"cvae_sha256": "0" * 64}, run / "checkpoint.pt", meta)


def test_finetune_weight_zero_needs_no_feature_net(tmp_path):
    from facevae.training.decoder_finetune import FinetuneConfig, finetune_decoder
    ck = _small_cvae(tmp_path)
    run = finetune_decoder(FinetuneConfig(cvae_checkpoint=str(ck), output_dir=str(tmp_path / "r"), max_steps=1,
                                          batch_size=4, perceptual_weight=0.0))
    assert (run / "checkpoint.pt").is_file()


def test_joint_shift_moves_both_images_equally():
    from facevae.training.decoder_finetune import joint_shift
    g = torch.Generator().manual_seed(0)
    x = torch.rand(2, 3, 16, 16)
    seen = set()
    for _ in range(20):
        a, b = joint_shift(x, 2 * x, g)
        assert a.shape == (2, 3, 13, 13)
        torch.testing.assert_close(b, 2 * a)
        seen.add(round(a.sum().item(), 4))
    assert len(seen) > 3  # offsets change
