"""Stage 2: beta weighting, image cache, latent traversals."""
import torch

from facevae.data.dataset import FaceDataset
from facevae.data.synthetic import make_synthetic_dataset
from facevae.evaluation.traversal import latent_traversal, top_kl_dims
from facevae.losses import vae_loss
from facevae.models.vae import VAE


def test_beta_weights_only_kl():
    torch.manual_seed(0)
    m = VAE(8, (8, 16, 32, 64)).double()  # float64: the total is large, the KL difference small
    x = torch.rand(4, 3, 64, 64, dtype=torch.float64)
    eps = torch.randn(4, 8, dtype=torch.float64)
    out = m(x, eps=eps)
    l1, l4 = vae_loss(x, out, 1.0, 0.1), vae_loss(x, out, 4.0, 0.1)
    torch.testing.assert_close(l1.recon_nll, l4.recon_nll)
    torch.testing.assert_close(l4.total - l1.total, 3.0 * l1.kl)


def test_cache_matches_disk(tmp_path):
    p = make_synthetic_dataset(tmp_path, n=8, attributes=["Smiling"], seed=0)
    a, b = FaceDataset(p, "train", ["Smiling"]), FaceDataset(p, "train", ["Smiling"], cache=True)
    assert len(a) == len(b) > 0
    for i in range(len(a)):
        torch.testing.assert_close(a[i]["image"], b[i]["image"])


def test_traversal_shape_and_only_one_dim_changes():
    torch.manual_seed(0)
    m = VAE(8, (8, 16, 32, 64)).eval()
    z0 = torch.zeros(8)
    zs, imgs = latent_traversal(m, z0, dims=[2, 5], values=torch.linspace(-3, 3, 7))
    assert zs.shape == (14, 8) and imgs.shape == (14, 3, 64, 64)
    diff = (zs - z0).abs() > 0
    assert diff[:7, 2].sum() == 6 and diff[:7].sum() == 6  # value 0 leaves z unchanged
    assert diff[7:, 5].sum() == 6 and diff[7:].sum() == 6


def test_top_kl_dims_orders_by_kl():
    assert top_kl_dims([0.1, 3.0, 0.0, 1.0], 2) == [1, 3]


def test_traverse_cli(tmp_path):
    import json

    from facevae.cli import main
    from facevae.config import load_config
    from facevae.training.loop import train
    mp = make_synthetic_dataset(tmp_path / "d", n=16, attributes=["Smiling"], seed=0)
    cfg = load_config(None, {"name": "t", "output_dir": str(tmp_path / "r"),
                             "data": {"manifest": str(mp), "attributes": ["Smiling"], "batch_size": 4},
                             "model": {"latent_dim": 8, "channels": [8, 16, 32, 64]},
                             "loss": {"beta": 4.0}, "train": {"max_steps": 2, "device": "cpu"}})
    run = train(cfg)
    out = tmp_path / "trav.png"
    assert main(["traverse", str(run / "checkpoint.pt"), "--n-dims", "3", "--steps", "5", "--out", str(out)]) == 0
    info = json.loads(out.with_suffix(".json").read_text())
    assert out.is_file() and len(info["dims"]) == 3
