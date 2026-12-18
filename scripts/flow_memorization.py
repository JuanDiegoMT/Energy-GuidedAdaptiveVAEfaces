"""Does the flow (or multi-scale EBM) prior copy training latents? Compare nearest-train-neighbour distances (latent space):
flow samples vs test posterior samples (real unseen faces). Ratio near 1 = no copying; << 1 = memorization.
Usage: python scripts/flow_memorization.py <cvae checkpoint> <latent_cache.pt> <flow.pt> [guidance]"""
import json
import sys

import torch
from torch.utils.data import Subset

from facevae.cli import _load_model
from facevae.data.dataset import FaceDataset
from facevae.models.flow import sample_flow
from facevae.models.multiscale_energy import sample_multiscale
from facevae.training.ebm import cache_posterior
from facevae.training.flow import load_flow
from facevae.training.multiscale_ebm import load_multiscale

torch.set_num_threads(1)
ck_path, cache_path, flow_path = sys.argv[1:4]
w = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
model, ck = _load_model(ck_path)
train = torch.load(cache_path, weights_only=True)
data = ck["config"]["data"]
ds = FaceDataset(data["manifest"], "test", data["attributes"], cache=True)
test = cache_posterior(model, Subset(ds, range(2000)), 1, 0)
g = torch.Generator().manual_seed(0)
z0 = torch.randn(2000, model.latent_dim, generator=g)
if torch.load(flow_path, weights_only=True)["config"].get("kind", "velocity") == "energy":
    zf, _ = sample_multiscale(load_multiscale(flow_path)[0], z0, test["y"], 100, w)
else:
    zf = sample_flow(load_flow(flow_path)[0], z0, test["y"], 100, w)


def nn_dist(a, b):
    return torch.cat([torch.cdist(a[i:i + 500], b).min(1).values for i in range(0, len(a), 500)])


d_test, d_flow = nn_dist(test["z"], train["z"]), nn_dist(zf, train["z"])
d_prior = nn_dist(torch.randn(2000, model.latent_dim, generator=g), train["z"])
print(json.dumps({"guidance": w, "median_nn_test": d_test.median().item(), "median_nn_flow": d_flow.median().item(),
                  "median_nn_gauss": d_prior.median().item(),
                  "ratio_flow_over_test": (d_flow.median() / d_test.median()).item(),
                  "frac_flow_closer_than_test_p01": (d_flow < d_test.quantile(0.01)).float().mean().item()}))
