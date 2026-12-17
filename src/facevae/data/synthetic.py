"""Synthetic engineering fixture: cartoon 'faces' with known binary attributes.

FOR TESTS AND DEBUGGING ONLY. These are not faces and not CelebA labels.
Attribute effects: Smiling -> curved mouth, Eyeglasses -> dark frames,
Young -> lighter skin tone. Any other attribute name -> random label, no effect.
Two images share each synthetic identity, so identity-disjoint splits can be tested.
"""
from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw

from facevae.data.manifest import ManifestRow, assign_splits, write_manifest


def _draw(rng: random.Random, attrs: dict) -> Image.Image:
    bg = tuple(rng.randint(40, 200) for _ in range(3))
    im = Image.new("RGB", (64, 64), bg)
    d = ImageDraw.Draw(im)
    skin = (235, 200, 170) if attrs.get("Young") else (170, 130, 100)
    cx, cy = 32 + rng.randint(-3, 3), 32 + rng.randint(-3, 3)
    d.ellipse([cx - 20, cy - 24, cx + 20, cy + 24], fill=skin)
    for ex in (cx - 8, cx + 8):
        d.ellipse([ex - 3, cy - 9, ex + 3, cy - 3], fill=(30, 30, 30))
        if attrs.get("Eyeglasses"):
            d.rectangle([ex - 6, cy - 11, ex + 6, cy - 1], outline=(10, 10, 10), width=2)
    if attrs.get("Smiling"):
        d.arc([cx - 10, cy + 2, cx + 10, cy + 16], 20, 160, fill=(120, 20, 20), width=3)
    else:
        d.line([cx - 8, cy + 12, cx + 8, cy + 12], fill=(120, 20, 20), width=3)
    return im


def make_synthetic_dataset(out_dir, n: int = 64, attributes=("Smiling", "Eyeglasses", "Young"),
                           seed: int = 0) -> Path:
    out_dir = Path(out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        labels = {a: rng.random() < 0.5 for a in attributes}
        _draw(rng, labels).save(out_dir / "images" / f"syn{i:05d}.png")
        rows.append(ManifestRow(f"syn{i:05d}", f"images/syn{i:05d}.png", "", None, f"id{i // 2}",
                                [int(labels[a]) for a in attributes]))
    rows = assign_splits(rows, (0.75, 0.125, 0.125), seed=seed, by_identity=True)
    return write_manifest(rows, list(attributes), out_dir / "manifest.csv")
