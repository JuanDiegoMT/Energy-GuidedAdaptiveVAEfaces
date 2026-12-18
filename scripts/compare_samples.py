"""Visual check, same noise and labels in each block (rows of 10): real test images, posterior-mean
reconstructions, prior samples (flow or multi-scale EBM) w=1, flow samples w=3, then the w=3 samples with glasses forced 0 / forced 1.
Usage: python scripts/compare_samples.py <checkpoint> <flow.pt> <out.png>"""
import sys

import torch
from torchvision.utils import save_image

from facevae.cli import _load_model
from facevae.data.dataset import FaceDataset
from facevae.evaluation.protocol import generate, multiscale_prior
from facevae.training.flow import load_flow
from facevae.training.multiscale_ebm import load_multiscale

ck_path, flow_path, out = sys.argv[1:4]
model, ck = _load_model(ck_path)
d = ck["config"]["data"]
ds = FaceDataset(d["manifest"], "test", d["attributes"], cache=False)
b = [ds[i] for i in range(10)]
x, y = torch.stack([r["image"] for r in b]), torch.stack([r["attributes"] for r in b])
if torch.load(flow_path, weights_only=True)["config"].get("kind", "velocity") == "energy":
    net = load_multiscale(flow_path)[0]
    prior = {w: multiscale_prior(net, 100, w) for w in (1.0, 3.0)}
else:
    prior = {w: (load_flow(flow_path)[0], 100, w) for w in (1.0, 3.0)}
z0 = torch.randn(10, model.latent_dim, generator=torch.Generator().manual_seed(0))
k = d["attributes"].index("Eyeglasses")
y0, y1 = y.clone(), y.clone()
y0[:, k], y1[:, k] = 0.0, 1.0
with torch.no_grad():
    rec = model.decode(model.encode(x, y)[0], y)
rows = [x, rec] + [generate(model, z0, yy, flow=prior[w]) for yy, w in ((y, 1.0), (y, 3.0), (y0, 3.0), (y1, 3.0))]
grid = torch.cat(rows)
if x.min() < 0:
    grid = (grid + 1) / 2
save_image(grid.clamp(0, 1), out, nrow=10)
