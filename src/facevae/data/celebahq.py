"""CelebA-HQ (64x64) + CelebA attributes: parsers, verified join, image preparation.

Join rule: CelebA-HQ index ``idx`` -> ``orig_file`` (CelebA file name) through an
authoritative mapping file (``image_list.txt`` from the CelebA-HQ release, or
``CelebA-HQ-to-CelebA-mapping.txt``), then ``orig_file`` -> labels from
``list_attr_celeba.txt``. We never join by folder order or guessed names.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from facevae.data.manifest import ManifestRow, convert_pm1_label


def parse_celeba_attributes(path) -> tuple[list[str], dict[str, list[int | None]]]:
    """list_attr_celeba.txt: line1 = count, line2 = names, then 'file v1 .. vK' with -1/1."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    count = int(lines[0].strip())
    names = lines[1].split()
    table = {}
    for ln in lines[2:]:
        if not ln.strip():
            continue
        parts = ln.split()
        if len(parts) != len(names) + 1:
            raise ValueError(f"bad attribute row: {ln!r}")
        if parts[0] in table:
            raise ValueError(f"duplicate file in attributes: {parts[0]}")
        table[parts[0]] = [convert_pm1_label(v) for v in parts[1:]]
    if len(table) != count:
        raise ValueError(f"header says {count} rows, found {len(table)}")
    return names, table


def parse_hq_mapping(path) -> dict[int, tuple[int, str]]:
    """Whitespace table with header containing idx, orig_idx, orig_file. Returns idx -> (orig_idx, orig_file)."""
    lines = [ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    header = lines[0].split()
    for col in ("idx", "orig_idx", "orig_file"):
        if col not in header:
            raise ValueError(f"mapping header lacks {col!r}: {header}")
    ci, co, cf = header.index("idx"), header.index("orig_idx"), header.index("orig_file")
    out: dict[int, tuple[int, str]] = {}
    files: set[str] = set()
    for ln in lines[1:]:
        p = ln.split()
        idx = int(p[ci])
        if idx in out:
            raise ValueError(f"duplicate HQ idx {idx} in mapping")
        if p[cf] in files:
            raise ValueError(f"duplicate orig_file {p[cf]} in mapping (mapping must be one-to-one)")
        files.add(p[cf])
        out[idx] = (int(p[co]), p[cf])
    return out


def parse_identities(path) -> dict[str, str]:
    """identity_CelebA.txt: 'file identity' per line."""
    out = {}
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            f, i = ln.split()
            out[f] = i
    return out


def join_celebahq(mapping, attr_names, attr_table, identities, wanted, image_template="{idx}.png"):
    """Build manifest rows (split empty). Returns (rows, report)."""
    missing_names = [a for a in wanted if a not in attr_names]
    if missing_names:
        raise KeyError(f"attributes not in CelebA file: {missing_names}")
    cols = [attr_names.index(a) for a in wanted]
    rows, unmatched = [], []
    for idx in sorted(mapping):
        _, orig = mapping[idx]
        if orig not in attr_table:
            unmatched.append(idx)
            continue
        labels = attr_table[orig]
        rows.append(ManifestRow(f"hq{idx:05d}", "images/" + image_template.format(idx=idx), "",
                                orig, identities.get(orig) if identities else None,
                                [labels[c] for c in cols]))
    report = {"mapping_rows": len(mapping), "joined": len(rows), "unmatched_hq": unmatched,
              "with_identity": sum(r.identity is not None for r in rows)}
    return rows, report


def prepare_image(src, dst, size: int = 64) -> None:
    """RGB convert; if not already size x size, resize with Lanczos (documented transform)."""
    with Image.open(src) as im:
        im = im.convert("RGB")
        if im.size != (size, size):
            im = im.resize((size, size), Image.Resampling.LANCZOS)
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        im.save(dst)
