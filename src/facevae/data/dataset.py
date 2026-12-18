"""Native PyTorch Dataset over a validated manifest.

Batch contract (after default collate):
  image      float32 [B,3,64,64] in [0,1]  (only transform: PIL RGB -> /255)
  attributes float32 [B,K]  1/0; missing labels are 0 here AND attr_mask=False
  attr_mask  bool    [B,K]  True where the label exists
  id         list[str] of sample_id
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from facevae.data.manifest import read_manifest


class FaceDataset(Dataset):
    def __init__(self, manifest_path, split: str, attributes: list[str] | None = None,
                 limit: int | None = None, cache: bool = False, oversample: dict | None = None):
        self.manifest = read_manifest(manifest_path)
        names = self.manifest.attribute_names
        attributes = list(attributes or [])
        missing = [a for a in attributes if a not in names]
        if missing:
            raise KeyError(f"attributes not in manifest: {missing}; manifest has {names}")
        self.attributes = attributes
        self._cols = [names.index(a) for a in attributes]
        self.rows = [r for r in self.manifest.rows if r.split == split]
        if limit is not None:
            self.rows = self.rows[:limit]
        # oversample {attr: k}: rows with attr = 1 appear k times (deterministic; use for TRAIN only).
        for a, k in (oversample or {}).items():
            if a not in names:
                raise KeyError(f"oversample attribute not in manifest: {a}")
            c = names.index(a)
            self.rows = self.rows + [r for r in self.rows if r.attributes[c] == 1] * (int(k) - 1)
        self.root = Path(self.manifest.root)
        # cache=True: decode every image once into a uint8 array [N,64,64,3] (≈12 KB/image).
        self._cache = np.stack([self._load(r) for r in self.rows]) if cache and self.rows else None

    def _load(self, r) -> np.ndarray:
        with Image.open(self.root / r.image_path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        raw = self._cache[i] if self._cache is not None else self._load(r)
        arr = raw.astype(np.float32) / 255.0
        image = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        vals = [r.attributes[c] for c in self._cols]
        attrs = torch.tensor([0.0 if v is None else float(v) for v in vals], dtype=torch.float32)
        mask = torch.tensor([v is not None for v in vals], dtype=torch.bool)
        return {"image": image, "attributes": attrs, "attr_mask": mask, "id": r.sample_id}
