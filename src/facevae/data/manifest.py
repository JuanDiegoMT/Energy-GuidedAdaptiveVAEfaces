"""Dataset manifest: one CSV row per image.

Columns: sample_id, image_path (relative to the manifest folder), split,
original_id, identity, then one column per attribute named ``attr:<Name>``.
Attribute values: 1 = present, 0 = absent, empty = missing (never 0).
"""
from __future__ import annotations

import csv
import hashlib
import random
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

SPLITS = ("train", "val", "test")
_BASE = ["sample_id", "image_path", "split", "original_id", "identity"]


@dataclass
class ManifestRow:
    sample_id: str
    image_path: str
    split: str
    original_id: str | None
    identity: str | None
    attributes: list[int | None]


@dataclass
class Manifest:
    path: Path
    attribute_names: list[str]
    rows: list[ManifestRow]

    @property
    def root(self) -> Path:
        return self.path.parent


def convert_pm1_label(value: str) -> int | None:
    """CelebA encoding: '1' -> 1, '-1' -> 0, '' -> None (missing)."""
    v = value.strip()
    if v == "":
        return None
    if v == "1":
        return 1
    if v == "-1":
        return 0
    raise ValueError(f"label must be 1, -1 or empty, got {value!r}")


def _opt(s: str) -> str | None:
    return s if s != "" else None


def write_manifest(rows: list[ManifestRow], attribute_names: list[str], path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(_BASE + [f"attr:{a}" for a in attribute_names])
        for r in rows:
            if len(r.attributes) != len(attribute_names):
                raise ValueError(f"{r.sample_id}: {len(r.attributes)} labels for {len(attribute_names)} names")
            w.writerow([r.sample_id, r.image_path, r.split, r.original_id or "", r.identity or ""]
                       + ["" if a is None else int(a) for a in r.attributes])
    return path


def read_manifest(path) -> Manifest:
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[:5] != _BASE or not all(h.startswith("attr:") for h in header[5:]):
            raise ValueError(f"bad manifest header in {path}: {header}")
        names = [h[5:] for h in header[5:]]
        rows = []
        for line in reader:
            if len(line) != len(header):
                raise ValueError(f"row has {len(line)} fields, expected {len(header)}: {line}")
            attrs = []
            for v in line[5:]:
                if v not in ("", "0", "1"):
                    raise ValueError(f"{line[0]}: attribute value must be 0, 1 or empty, got {v!r}")
                attrs.append(None if v == "" else int(v))
            rows.append(ManifestRow(line[0], line[1], line[2], _opt(line[3]), _opt(line[4]), attrs))
    return Manifest(path=path, attribute_names=names, rows=rows)


def manifest_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class ValidationReport:
    n_rows: int = 0
    split_counts: dict = field(default_factory=dict)
    label_counts: dict = field(default_factory=dict)  # attr -> {"0": n, "1": n, "missing": n}
    duplicate_ids: list = field(default_factory=list)
    bad_splits: list = field(default_factory=list)
    missing_images: list = field(default_factory=list)
    unreadable: list = field(default_factory=list)
    wrong_size: list = field(default_factory=list)
    non_rgb: list = field(default_factory=list)  # convertible, reported for audit
    identity_overlap: dict = field(default_factory=dict)  # identity -> splits (leak)
    duplicate_pixels: list = field(default_factory=list)  # groups of sample_ids with equal pixels
    rows_with_identity: int = 0

    @property
    def ok(self) -> bool:
        return not (self.duplicate_ids or self.bad_splits or self.missing_images
                    or self.unreadable or self.wrong_size or self.identity_overlap)


def validate_manifest(m: Manifest, root=None, check_images: bool = True, image_size: int = 64) -> ValidationReport:
    root = Path(root) if root is not None else m.root
    rep = ValidationReport(n_rows=len(m.rows))
    seen, id_splits, pix = set(), {}, {}
    for a in m.attribute_names:
        rep.label_counts[a] = {}
    for r in m.rows:
        if r.sample_id in seen:
            rep.duplicate_ids.append(r.sample_id)
            continue
        seen.add(r.sample_id)
        if r.split not in SPLITS:
            rep.bad_splits.append(r.sample_id)
        rep.split_counts[r.split] = rep.split_counts.get(r.split, 0) + 1
        for a, v in zip(m.attribute_names, r.attributes):
            k = "missing" if v is None else str(v)
            rep.label_counts[a][k] = rep.label_counts[a].get(k, 0) + 1
        if r.identity is not None:
            rep.rows_with_identity += 1
            id_splits.setdefault(r.identity, set()).add(r.split)
        if not check_images:
            continue
        p = root / r.image_path
        if not p.is_file():
            rep.missing_images.append(r.sample_id)
            continue
        try:
            with Image.open(p) as im:
                if im.mode != "RGB":
                    rep.non_rgb.append(r.sample_id)
                if im.size != (image_size, image_size):
                    rep.wrong_size.append(r.sample_id)
                    continue
                digest = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
        except OSError:
            rep.unreadable.append(r.sample_id)
            continue
        pix.setdefault(digest, []).append(r.sample_id)
    rep.identity_overlap = {i: sorted(s) for i, s in id_splits.items() if len(s) > 1}
    rep.duplicate_pixels = [ids for ids in pix.values() if len(ids) > 1]
    return rep


def assign_splits(rows: list[ManifestRow], fractions=(0.8, 0.1, 0.1), seed: int = 0,
                  by_identity: bool = True) -> list[ManifestRow]:
    """Reproducible split. by_identity=True keeps each identity in one split."""
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    if by_identity:
        if any(r.identity is None for r in rows):
            raise ValueError("identity-disjoint split needs identity for every row")
        groups = sorted({r.identity for r in rows})
        key = lambda r: r.identity  # noqa: E731
    else:
        groups = sorted(r.sample_id for r in rows)
        key = lambda r: r.sample_id  # noqa: E731
    random.Random(seed).shuffle(groups)
    n = len(groups)
    n_train = round(fractions[0] * n)
    n_val = round(fractions[1] * n)
    where = {}
    for i, g in enumerate(groups):
        where[g] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return [ManifestRow(r.sample_id, r.image_path, where[key(r)], r.original_id, r.identity, list(r.attributes))
            for r in rows]


def drop_cross_split_duplicates(rows: list[ManifestRow], groups: list[list[str]]) -> tuple[list[ManifestRow], list[str]]:
    """Pixel-identical images in different splits leak test data. Keep the copy in the
    earliest split (train < val < test) and drop the others. Same-split duplicates stay."""
    split_of = {r.sample_id: r.split for r in rows}
    rank = {s: i for i, s in enumerate(SPLITS)}
    drop = set()
    for g in groups:
        ids = [i for i in g if i in split_of]
        if len({split_of[i] for i in ids}) < 2:
            continue
        best = min(rank[split_of[i]] for i in ids)
        drop |= {i for i in ids if rank[split_of[i]] > best}
    return [r for r in rows if r.sample_id not in drop], sorted(drop)
