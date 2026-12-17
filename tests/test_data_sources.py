"""Dataset batch contract, synthetic fixture, and CelebA(-HQ) file parsers.

The CelebA text files here are tiny format fixtures written by the test.
They are not real labels.
"""
import pytest
import torch
from torch.utils.data import DataLoader

from facevae.data.celebahq import join_celebahq, parse_celeba_attributes, parse_hq_mapping, parse_identities
from facevae.data.dataset import FaceDataset
from facevae.data.manifest import read_manifest, validate_manifest
from facevae.data.synthetic import make_synthetic_dataset

ATTRS = ["Smiling", "Eyeglasses", "Young"]


def test_synthetic_dataset_and_batch_contract(tmp_path):
    mpath = make_synthetic_dataset(tmp_path, n=24, attributes=ATTRS, seed=0)
    m = read_manifest(mpath)
    assert validate_manifest(m, tmp_path).ok
    ds = FaceDataset(mpath, split="train", attributes=["Young", "Smiling"])
    batch = next(iter(DataLoader(ds, batch_size=4)))
    assert batch["image"].dtype == torch.float32 and batch["image"].shape == (4, 3, 64, 64)
    assert 0 <= batch["image"].min() and batch["image"].max() <= 1
    assert batch["attributes"].shape == (4, 2) and batch["attr_mask"].shape == (4, 2)
    assert len(batch["id"]) == 4
    # attribute order follows the request, not the file
    row = next(r for r in m.rows if r.split == "train")
    first = ds[0]
    assert first["attributes"].tolist() == [float(row.attributes[2]), float(row.attributes[0])]


def test_dataset_rejects_unknown_attribute(tmp_path):
    mpath = make_synthetic_dataset(tmp_path, n=8, attributes=ATTRS, seed=0)
    with pytest.raises(KeyError, match="Bald"):
        FaceDataset(mpath, split="train", attributes=["Bald"])


def _write(p, text):
    p.write_text(text, encoding="utf-8")
    return p


def test_parse_celeba_files_and_join(tmp_path):
    attrs = _write(tmp_path / "list_attr_celeba.txt",
                   "3\nSmiling Young Eyeglasses\n"
                   "000001.jpg  1 -1 -1\n000002.jpg -1  1  1\n000003.jpg  1  1 -1\n")
    mapping = _write(tmp_path / "map.txt",
                     "idx orig_idx orig_file\n0 1 000002.jpg\n1 0 000001.jpg\n2 9 000099.jpg\n")
    ident = _write(tmp_path / "identity_CelebA.txt", "000001.jpg 10\n000002.jpg 11\n")
    names, table = parse_celeba_attributes(attrs)
    assert names == ["Smiling", "Young", "Eyeglasses"]
    assert table["000002.jpg"] == [0, 1, 1]
    maps = parse_hq_mapping(mapping)
    assert maps[0] == (1, "000002.jpg")
    rows, report = join_celebahq(maps, names, table, parse_identities(ident),
                                 wanted=["Smiling", "Eyeglasses"], image_template="{idx}.jpg")
    assert [r.sample_id for r in rows] == ["hq00000", "hq00001"]
    assert rows[0].original_id == "000002.jpg" and rows[0].identity == "11"
    assert rows[0].attributes == [0, 1]
    assert report["unmatched_hq"] == [2]
    assert report["mapping_rows"] == 3


def test_mapping_rejects_duplicate_hq_index(tmp_path):
    bad = _write(tmp_path / "map.txt", "idx orig_idx orig_file\n0 1 a.jpg\n0 2 b.jpg\n")
    with pytest.raises(ValueError, match="duplicate"):
        parse_hq_mapping(bad)
