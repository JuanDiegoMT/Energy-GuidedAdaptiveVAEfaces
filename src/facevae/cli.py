"""Command line: python -m facevae.cli <command> ...  (or `facevae` after pip install -e .)"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

import torch

from facevae.config import load_config, parse_set


def _env(_):
    from facevae.training.loop import environment_info, resolve_device
    print(json.dumps(environment_info(resolve_device("auto")), indent=2))
    return 0


def _make_synth(a):
    from facevae.data.synthetic import make_synthetic_dataset
    p = make_synthetic_dataset(a.out, n=a.n, attributes=a.attributes, seed=a.seed)
    print(f"wrote {p} (SYNTHETIC engineering fixture, not faces)")
    return 0


def _validate(a):
    from facevae.data.manifest import manifest_sha256, read_manifest, validate_manifest
    m = read_manifest(a.manifest)
    rep = validate_manifest(m, a.root, check_images=not a.no_images)
    d = dataclasses.asdict(rep) | {"ok": rep.ok, "sha256": manifest_sha256(a.manifest),
                                   "attribute_order": m.attribute_names}
    text = json.dumps(d, indent=2)
    print(text)
    if a.json:
        Path(a.json).write_text(text)
    return 0 if rep.ok else 1


def _dedupe(a):
    from facevae.data.manifest import drop_cross_split_duplicates, read_manifest, validate_manifest, write_manifest
    m = read_manifest(a.manifest)
    rep = validate_manifest(m)
    rows, dropped = drop_cross_split_duplicates(m.rows, rep.duplicate_pixels)
    write_manifest(rows, m.attribute_names, a.manifest)
    print(json.dumps({"duplicate_groups": len(rep.duplicate_pixels), "dropped": dropped, "rows": len(rows)}))
    return 0


def _prepare(a):
    from facevae.data.celebahq import join_celebahq, parse_celeba_attributes, parse_hq_mapping, \
        parse_identities, prepare_image
    from facevae.data.manifest import assign_splits, write_manifest
    names, table = parse_celeba_attributes(a.celeba_attrs)
    ids = parse_identities(a.identities) if a.identities else None
    rows, report = join_celebahq(parse_hq_mapping(a.mapping), names, table, ids, a.attributes, a.out_template)
    out = Path(a.out)
    src_dir = Path(a.hq_dir)
    kept, missing_src, jobs = [], [], []
    for r in rows:
        idx = int(r.sample_id[2:])
        src = src_dir / a.src_template.format(idx=idx)
        if not src.is_file():
            missing_src.append(idx)
            continue
        jobs.append((src, out / r.image_path))
        kept.append(r)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(prepare_image, [j[0] for j in jobs], [j[1] for j in jobs], chunksize=64))
    by_id = ids is not None and all(r.identity for r in kept)
    rows = assign_splits(kept, (0.8, 0.1, 0.1), seed=a.split_seed, by_identity=by_id)
    p = write_manifest(rows, a.attributes, out / "manifest.csv")
    report |= {"missing_source_images": len(missing_src), "written": len(rows),
               "split_policy": "identity-disjoint" if by_id else "image-disjoint (identity leakage possible)"}
    (out / "prepare_report.json").write_text(json.dumps(report | {"unmatched_hq": report["unmatched_hq"][:50]},
                                                        indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "unmatched_hq"}, indent=2))
    print(f"manifest: {p}")
    return 0


def _train(a):
    from facevae.training.loop import train
    cfg = load_config(a.config, parse_set(a.set))
    run = train(cfg, resume=a.resume)
    print(f"run dir: {run}")
    return 0


def _load_model(ckpt):
    from facevae.training.checkpoint import load_checkpoint
    from facevae.training.loop import build_model
    ck = load_checkpoint(ckpt)
    model = build_model(ck["config"]["model"])
    model.load_state_dict(ck["model"])
    return model.eval(), ck


def _sample(a):
    from facevae.sampling.gaussian import save_prior_samples
    model, _ = _load_model(a.checkpoint)
    print(save_prior_samples(model, a.n, a.seed, a.out))
    return 0


def _reconstruct(a):
    from facevae.data.dataset import FaceDataset
    from facevae.sampling.gaussian import save_reconstructions
    model, ck = _load_model(a.checkpoint)
    ds = FaceDataset(ck["config"]["data"]["manifest"], a.split, ck["config"]["data"]["attributes"])
    m = save_reconstructions(model, ds, a.n, a.out) | {"split": a.split, "checkpoint": str(a.checkpoint)}
    Path(a.out).with_suffix(".json").write_text(json.dumps(m, indent=2))
    print(json.dumps({k: v for k, v in m.items() if k != "ids"}, indent=2))
    return 0


def _traverse(a):
    from torch.utils.data import DataLoader

    from facevae.data.dataset import FaceDataset
    from facevae.evaluation.traversal import save_traversal, top_kl_dims
    from facevae.losses import kl_per_dim
    model, ck = _load_model(a.checkpoint)
    ds = FaceDataset(ck["config"]["data"]["manifest"], a.split, ck["config"]["data"]["attributes"], limit=a.n_eval)
    batch = next(iter(DataLoader(ds, batch_size=len(ds), shuffle=False)))
    with torch.no_grad():
        mu, logvar = model.encode(batch["image"])
    kl = kl_per_dim(mu, logvar)
    dims = top_kl_dims(kl, a.n_dims)
    values = torch.linspace(-a.range, a.range, a.steps)
    z0 = mu[a.base_index] if a.base_index >= 0 else torch.zeros(model.latent_dim)
    save_traversal(model, z0, dims, values, a.out)
    info = {"dims": dims, "kl": [round(kl[d].item(), 3) for d in dims], "values": values.tolist(),
            "base": batch["id"][a.base_index] if a.base_index >= 0 else "zero", "split": a.split}
    Path(a.out).with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="facevae")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env", help="print environment").set_defaults(fn=_env)
    s = sub.add_parser("make-synthetic", help="write the synthetic test fixture")
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=64)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--attributes", nargs="+", default=["Smiling", "Eyeglasses", "Young"])
    s.set_defaults(fn=_make_synth)
    s = sub.add_parser("validate-manifest")
    s.add_argument("manifest")
    s.add_argument("--root", default=None)
    s.add_argument("--json", default=None)
    s.add_argument("--no-images", action="store_true")
    s.set_defaults(fn=_validate)
    s = sub.add_parser("dedupe-manifest", help="drop val/test copies of pixel-identical train images (in place)")
    s.add_argument("manifest")
    s.set_defaults(fn=_dedupe)
    s = sub.add_parser("prepare-celebahq", help="join CelebA-HQ images with CelebA labels")
    s.add_argument("--hq-dir", required=True, help="folder with CelebA-HQ images")
    s.add_argument("--src-template", default="{idx}.jpg", help="source file name, e.g. {idx}.jpg")
    s.add_argument("--mapping", required=True, help="image_list.txt or CelebA-HQ-to-CelebA-mapping.txt")
    s.add_argument("--celeba-attrs", required=True, help="list_attr_celeba.txt")
    s.add_argument("--identities", default=None, help="identity_CelebA.txt (optional)")
    s.add_argument("--attributes", nargs="+", default=["Smiling", "Eyeglasses", "Young"])
    s.add_argument("--out", required=True)
    s.add_argument("--out-template", default="{idx:05d}.png")
    s.add_argument("--split-seed", type=int, default=0)
    s.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    s.set_defaults(fn=_prepare)
    s = sub.add_parser("train")
    s.add_argument("--config", required=True)
    s.add_argument("--set", action="append", default=[], help="override, e.g. train.max_steps=100")
    s.add_argument("--resume", default=None)
    s.set_defaults(fn=_train)
    s = sub.add_parser("sample")
    s.add_argument("checkpoint")
    s.add_argument("--n", type=int, default=64)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_sample)
    s = sub.add_parser("reconstruct")
    s.add_argument("checkpoint")
    s.add_argument("--split", default="val", choices=["train", "val", "test"])
    s.add_argument("--n", type=int, default=8)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_reconstruct)
    s = sub.add_parser("traverse", help="latent traversals of the highest-KL dimensions")
    s.add_argument("checkpoint")
    s.add_argument("--split", default="val", choices=["train", "val", "test"])
    s.add_argument("--n-eval", type=int, default=512, help="images used to rank dims by KL")
    s.add_argument("--n-dims", type=int, default=10)
    s.add_argument("--steps", type=int, default=9)
    s.add_argument("--range", type=float, default=3.0)
    s.add_argument("--base-index", type=int, default=0, help="-1 = z0 is zero")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_traverse)
    return p


def main(argv=None) -> int:
    torch.set_num_threads(os.cpu_count() or 1)
    a = build_parser().parse_args(argv)
    return a.fn(a)


def entry():
    sys.exit(main())


if __name__ == "__main__":
    entry()
