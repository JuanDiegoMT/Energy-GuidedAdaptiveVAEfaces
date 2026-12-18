"""Visual check, same noise and labels in each block (rows of 10): real test images, posterior-mean
reconstructions, flow samples w=1, flow samples w=3, then the w=3 samples with glasses forced 0 / forced 1.
Usage: python scripts/compare_samples.py <checkpoint> <flow.pt> <out.png>"""
import sys

import torch
from torchvision.utils import save_image

from facevae.cli import _load_model
from facevae.data.dataset import FaceDataset
from facevae.evaluation.protocol import generate
from facevae.training.flow import load_flow

ck_path, flow_path, out = sys.argv[1:4]
model, ck = _load_model(ck_path)
d = ck["config"]["data"]
ds = FaceDataset(d["manifest"], "test", d["attributes"], cache=False)
b = [ds[i] for i in range(10)]
x, y = torch.stack([r["image"] for r in b]), torch.stack([r["attributes"] for r in b])
net, _ = load_flow(flow_path)
z0 = torch.randn(10, model.latent_dim, generator=torch.Generator().manual_seed(0))
k = d["attributes"].index("Eyeglasses")
y0, y1 = y.clone(), y.clone()
y0[:, k], y1[:, k] = 0.0, 1.0
with torch.no_grad():
    rec = model.decode(model.encode(x, y)[0], y)
rows = [x, rec] + [generate(model, z0, yy, flow=(net, 100, w)) for yy, w in ((y, 1.0), (y, 3.0), (y0, 3.0), (y1, 3.0))]
grid = torch.cat(rows)
if x.min() < 0:
    grid = (grid + 1) / 2
save_image(grid.clamp(0, 1), out, nrow=10)
