"""FID when the latent prior is perfect: decode z ~ q(z | x, y) of the first 2,000 REAL images of a split.
A better latent prior cannot be expected to go far below this; the rest of the gap belongs to the decoder.
Usage: python scripts/decoder_ceiling.py <split> <checkpoint...>"""
import json
import sys

import torch
from torch.utils.data import Subset

from facevae.cli import _load_model
from facevae.data.dataset import FaceDataset
from facevae.evaluation.fid import fid_from_features, inception_features
from facevae.evaluation.protocol import generate, real_features
from facevae.training.ebm import cache_posterior

split = sys.argv[1]
for path in sys.argv[2:]:
    model, ck = _load_model(path)
    d = ck["config"]["data"]
    c = cache_posterior(model, Subset(FaceDataset(d["manifest"], split, d["attributes"], cache=True), range(2000)), 1, 0)
    f = inception_features(generate(model, c["z"], c["y"]))
    print(json.dumps({"checkpoint": path, "split": split,
                      "fid_posterior_samples": fid_from_features(f, real_features(d["manifest"], split, "artifacts/eval_cache"))}), flush=True)
