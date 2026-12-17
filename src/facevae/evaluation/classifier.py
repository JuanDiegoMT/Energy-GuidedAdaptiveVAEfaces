"""Stage 6: independent attribute classifier (trained here; deviation: no pretrained CelebA classifier).

Trained only on the TRAIN split, model selection on VAL, reliability reported on VAL/TEST real images.
It never sees generated images during training and is not used for guidance.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader


class AttrClassifier(nn.Module):
    def __init__(self, n_attr: int, dropout: float = 0.0, width: int = 32):
        super().__init__()
        c = [width, width * 2, width * 4, width * 8]
        layers, cin = [], 3
        for co in c:
            layers += [nn.Conv2d(cin, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(),
                       nn.Conv2d(co, co, 3, stride=2, padding=1), nn.BatchNorm2d(co), nn.ReLU()]
            cin = co
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(c[-1], n_attr))

    def forward(self, x):  # logits [B,K]
        return self.head(self.features(x))


def attribute_metrics(p: torch.Tensor, y: torch.Tensor, names, threshold: float = 0.5) -> dict:
    pred = (p >= threshold).float()
    out = {}
    for k, n in enumerate(names):
        t, q = y[:, k], pred[:, k]
        pos, neg = t == 1, t == 0
        tpr = (q[pos] == 1).float().mean().item() if pos.any() else float("nan")
        tnr = (q[neg] == 0).float().mean().item() if neg.any() else float("nan")
        out[n] = {"accuracy": (q == t).float().mean().item(), "balanced_accuracy": (tpr + tnr) / 2,
                  "tpr": tpr, "tnr": tnr, "positive_rate_true": t.mean().item(), "positive_rate_pred": q.mean().item()}
    out["joint_accuracy"] = (pred == y).all(1).float().mean().item()
    return out


@torch.no_grad()
def predict(model, images: torch.Tensor, batch: int = 256) -> torch.Tensor:
    model.eval()
    return torch.cat([torch.sigmoid(model(images[i:i + batch])) for i in range(0, len(images), batch)])


def _stack(ds):
    """uint8 images [N,3,64,64] (4x less RAM than float) and float labels [N,K]."""
    x = torch.from_numpy(ds._cache).permute(0, 3, 1, 2).contiguous()
    y = torch.tensor([[float(r.attributes[c]) for c in ds._cols] for r in ds.rows])
    return x, y


def train_classifier(manifest, attributes, out_dir, steps: int = 1500, batch: int = 128, lr: float = 1e-3,
                     dropout: float = 0.3, seed: int = 0, eval_every: int = 250) -> Path:
    from facevae.data.dataset import FaceDataset
    torch.manual_seed(seed)
    tr = FaceDataset(manifest, "train", attributes, cache=True)
    va = FaceDataset(manifest, "val", attributes, cache=True)
    xtr, ytr = _stack(tr)
    xva, yva = _stack(va)
    m = AttrClassifier(len(attributes), dropout)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    # positive-class weights against imbalance (Eyeglasses ~5 %), fitted on TRAIN labels only
    pos_w = ((1 - ytr.mean(0)) / ytr.mean(0).clamp_min(1e-3)).clamp(max=10)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    g = torch.Generator().manual_seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best, log, t0 = -1.0, [], time.time()
    for step in range(1, steps + 1):
        m.train()
        idx = torch.randint(0, len(xtr), (batch,), generator=g)
        x = xtr[idx].float() / 255
        flip = torch.rand(batch, generator=g) < 0.5  # label-preserving augmentation: horizontal flip
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        loss = lossf(m(x), ytr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % eval_every == 0 or step == steps:
            met = attribute_metrics(predict(m, xva.float() / 255), yva, attributes)
            score = sum(met[a]["balanced_accuracy"] for a in attributes) / len(attributes)
            log.append({"step": step, "loss": loss.item(), "val_mean_balanced_accuracy": score,
                        "seconds": round(time.time() - t0, 1)})
            if score > best:
                best = score
                torch.save({"model": m.state_dict(), "attributes": list(attributes), "dropout": dropout,
                            "step": step, "pos_weight": pos_w.tolist()}, out / "classifier.pt")
    (out / "classifier_log.json").write_text(json.dumps(log, indent=2))
    return out / "classifier.pt"


def load_classifier(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = AttrClassifier(len(ck["attributes"]), ck["dropout"])
    m.load_state_dict(ck["model"])
    return m.eval(), ck
