"""Manifest contract: labels, validation, splits, hashing."""
import pytest
from PIL import Image

from facevae.data.manifest import (
    ManifestRow,
    assign_splits,
    convert_pm1_label,
    manifest_sha256,
    read_manifest,
    validate_manifest,
    write_manifest,
)


def _img(path, size=64, mode="RGB"):
    Image.new(mode, (size, size), color=0).save(path)


def _row(i, identity=None, split="train", attrs=(1, 0)):
    return ManifestRow(
        sample_id=f"s{i}", image_path=f"img{i}.png", split=split,
        original_id=None, identity=identity, attributes=list(attrs),
    )


def test_pm1_conversion_keeps_missing_distinct():
    assert convert_pm1_label("1") == 1
    assert convert_pm1_label("-1") == 0
    assert convert_pm1_label("") is None
    with pytest.raises(ValueError):
        convert_pm1_label("0")


def test_roundtrip_and_hash_stable(tmp_path):
    rows = [_row(0, "7"), _row(1, None, attrs=(None, 1))]
    p = tmp_path / "m.csv"
    write_manifest(rows, ["Smiling", "Young"], p)
    m = read_manifest(p)
    assert m.attribute_names == ["Smiling", "Young"]
    assert m.rows[1].attributes == [None, 1]
    assert m.rows[0].identity == "7" and m.rows[1].identity is None
    h = manifest_sha256(p)
    write_manifest(rows, ["Smiling", "Young"], p)
    assert manifest_sha256(p) == h


def test_validation_reports_errors(tmp_path):
    _img(tmp_path / "img0.png")
    _img(tmp_path / "img1.png", size=32)  # wrong size
    _img(tmp_path / "img3.png", mode="L")  # grayscale: converted, reported
    rows = [_row(0, "a"), _row(1, "b"), _row(2, "c"), _row(0, "d"), _row(3, "a", split="test")]
    p = tmp_path / "m.csv"
    write_manifest(rows, ["Smiling", "Young"], p)
    rep = validate_manifest(read_manifest(p), tmp_path)
    assert rep.duplicate_ids == ["s0"]
    assert rep.missing_images == ["s2"]
    assert rep.wrong_size == ["s1"]
    assert rep.non_rgb == ["s3"]
    assert rep.identity_overlap == {"a": ["test", "train"]}
    assert not rep.ok


def test_validation_passes_clean(tmp_path):
    for i in range(2):
        _img(tmp_path / f"img{i}.png")
    p = tmp_path / "m.csv"
    write_manifest([_row(0, "a"), _row(1, "b", split="val")], ["Smiling", "Young"], p)
    rep = validate_manifest(read_manifest(p), tmp_path)
    assert rep.ok, rep
    assert rep.split_counts == {"train": 1, "val": 1}
    assert rep.label_counts["Smiling"] == {"1": 2}


def test_identity_disjoint_split_is_reproducible():
    rows = [_row(i, identity=str(i // 3), split="") for i in range(60)]
    a = assign_splits(rows, (0.8, 0.1, 0.1), seed=3, by_identity=True)
    b = assign_splits(rows, (0.8, 0.1, 0.1), seed=3, by_identity=True)
    assert [r.split for r in a] == [r.split for r in b]
    by_id = {}
    for r in a:
        by_id.setdefault(r.identity, set()).add(r.split)
    assert all(len(s) == 1 for s in by_id.values())
    assert {r.split for r in a} == {"train", "val", "test"}


def test_identity_split_requires_identity():
    with pytest.raises(ValueError, match="identity"):
        assign_splits([_row(0)], (0.8, 0.1, 0.1), seed=0, by_identity=True)


def test_drop_cross_split_duplicates_keeps_train_copy():
    from facevae.data.manifest import ManifestRow, drop_cross_split_duplicates
    rows = [ManifestRow(i, f"{i}.png", s, None, None, []) for i, s in
            [("a", "train"), ("b", "test"), ("c", "val"), ("d", "test"), ("e", "train"), ("f", "train")]]
    kept, dropped = drop_cross_split_duplicates(rows, [["a", "b"], ["c", "d"], ["e", "f"]])
    assert dropped == ["b", "d"]
    assert [r.sample_id for r in kept] == ["a", "c", "e", "f"]
