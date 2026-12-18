"""Diagnostic: does the CVAE decoder use y, or does z already carry the attribute?
For real test images WITH attribute k: encode with true y, decode with y_k = 1 and y_k = 0 (same z = mu).
If the classifier still sees the attribute when y_k = 0, the information sits in z, not in y.
Usage: python scripts/diag_condition_use.py <checkpoint> <classifier> [attribute]"""
import json
import sys

import torch

torch.set_num_threads(2)
from facevae.cli import _load_model  # noqa: E402
from facevae.data.dataset import FaceDataset  # noqa: E402
from facevae.evaluation.classifier import _stack, load_classifier, predict  # noqa: E402

ck, clf_path = sys.argv[1], sys.argv[2]
attr = sys.argv[3] if len(sys.argv) > 3 else "Eyeglasses"
model, c = _load_model(ck)
names = c["config"]["data"]["attributes"]
k = names.index(attr)
clf, _ = load_classifier(clf_path)
x, y = _stack(FaceDataset(c["config"]["data"]["manifest"], "test", names, cache=True))
sel = y[:, k] == 1
x, y = x[sel][:200].float() / 255, y[sel][:200]
with torch.no_grad():
    mu, _ = model.encode(x, y)
    y0, y1 = y.clone(), y.clone()
    y0[:, k] = 0
    p1 = predict(clf, model.decode(mu, y1))[:, k]
    p0 = predict(clf, model.decode(mu, y0))[:, k]
    pr = predict(clf, model.decode(torch.zeros_like(mu), y1))[:, k]
out = {"attribute": attr, "n": int(sel.sum().clamp(max=200)), "rate_with_y1": (p1 >= .5).float().mean().item(),
       "rate_with_y0_same_z": (p0 >= .5).float().mean().item(), "rate_z0_y1": (pr >= .5).float().mean().item()}
print(json.dumps(out))
