"""Grid (rows of 10): real test images, spatial reconstructions, coarse samples, final samples (same noise), then
final samples with glasses forced 0 / 1. Usage: compare_cascade.py <spatial ckpt> <fine flow.pt> <base ckpt> <base flow.pt> <out> [w]"""
import sys

import torch
from torchvision.utils import save_image

from facevae.cli import _load_model
from facevae.data.dataset import FaceDataset
from facevae.evaluation.protocol import cascade_prior, generate

ck_path, fine, base, bprior, out = sys.argv[1:6]
model, ck = _load_model(ck_path)
d = ck["config"]["data"]
ds = FaceDataset(d["manifest"], "test", d["attributes"], cache=False)
b = [ds[i] for i in range(10)]
x, y = torch.stack([r["image"] for r in b]), torch.stack([r["attributes"] for r in b])
prior = cascade_prior(fine, base, bprior, 50, float(sys.argv[6]) if len(sys.argv) > 6 else 1.0)
z0 = torch.randn(10, model.latent_dim, generator=torch.Generator().manual_seed(0))
k = d["attributes"].index("Eyeglasses")
with torch.no_grad():
    rows = [x, model.decode(model.encode(x, y)[0], y)]
s = generate(model, z0, y, flow=prior)
rows += [prior.coarse, s]
for v in (0.0, 1.0):
    yy = y.clone()
    yy[:, k] = v
    rows.append(generate(model, z0, yy, flow=prior))
save_image(torch.cat(rows).clamp(0, 1), out, nrow=10)
