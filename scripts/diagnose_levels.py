"""Which level of the two-level prior loses the most FID? Same 2,000 TRAIN faces (their labels) for every row,
FID against the real faces of <split>, so no row sees the reference faces.
  A  full prior: level 1 (vector EBM) -> coarse image -> level 2 (detail EBM) -> decoder
  B  real coarse image: level-1 latent of the real face (z ~ q, vector CVAE) -> level 2 (detail EBM) -> decoder
  C  real level-2 latent (z ~ q, spatial CVAE) -> decoder (decoder limit)
A - B = cost of the level-1 prior; B - C = cost of the level-2 prior; C = cost of the decoder.
Usage: python scripts/diagnose_levels.py <seed> <split> <guidance> [guide.pt]   (guide: autoguidance weak net)"""
import glob
import json
import sys
import time

import torch
from torch.utils.data import Subset

from facevae.cli import _load_model
from facevae.data.dataset import FaceDataset
from facevae.evaluation.fid import fid_from_features, inception_features
from facevae.evaluation.protocol import BATCH, cascade_prior, generate, real_features
from facevae.models.multiscale_energy import Autoguided, WithContext, sample_multiscale
from facevae.training.ebm import cache_posterior
from facevae.training.multiscale_ebm import load_multiscale

seed, split, w = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
guide = sys.argv[4] if len(sys.argv) > 4 else None
one = lambda p: glob.glob(p)[0]
R = "artifacts/runs/"
B, BP = one(R + f"decft_s{seed}_n2000_p0-*/checkpoint.pt"), one(R + f"ms_ebm_s{seed}-*/flow.pt")
DEC = one(R + f"decft_spatial_s{seed}_n6000_p3000_a1.0_s500-*/checkpoint.pt")
FP = one(R + f"cascade_ebm_s{seed}_n10000-*/flow.pt")
base, bck = _load_model(B)
model, ck = _load_model(DEC)
d = ck["config"]["data"]
faces = Subset(FaceDataset(d["manifest"], "train", d["attributes"], cache=True), range(2000))
real = real_features(d["manifest"], split, "artifacts/eval_cache")
fid = lambda x: fid_from_features(inception_features(x), real)
out = {"seed": seed, "split": split, "guidance": w, "guide": guide, "faces": "first 2,000 train faces"}
cb = cache_posterior(base, faces, 1, seed + 7)
y = cb["y"]
z0 = torch.randn(len(y), model.latent_dim, generator=torch.Generator().manual_seed(seed))

t = time.time()
out["A_full_prior"] = fid(generate(model, z0, y, flow=cascade_prior(FP, B, BP, 50, w, 3.0, seed, guide=guide)))
print(json.dumps(out), flush=True)

net, _ = load_multiscale(FP)
if guide:
    net = Autoguided(net, load_multiscale(guide)[0], w)
with torch.no_grad():
    coarse = torch.cat([base.decode(cb["z"][i:i + BATCH], y[i:i + BATCH]) for i in range(0, len(y), BATCH)])
zs = [sample_multiscale(WithContext(net, coarse[i:i + BATCH]), z0[i:i + BATCH], y[i:i + BATCH], 50,
                        1.0 if guide else w)[0] for i in range(0, len(y), BATCH)]
out["B_real_coarse"] = fid(generate(model, torch.cat(zs), y))
print(json.dumps(out), flush=True)

cf = cache_posterior(model, faces, 1, seed + 9)
out["C_real_level2_latent"] = fid(generate(model, cf["z"], cf["y"]))
out["coarse_only"] = fid(coarse)  # the level-1 reconstruction itself, for reference
out["seconds"] = time.time() - t
print(json.dumps(out), flush=True)
