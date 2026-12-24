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
    model = build_model(ck["config"])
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


def _train_flow(a):
    from facevae.training.flow import load_flow_config, train_flow
    print(f"run dir: {train_flow(load_flow_config(a.config, parse_set(a.set)))}")
    return 0


def _finetune_decoder(a):
    from facevae.training.decoder_finetune import FinetuneConfig, finetune_decoder
    cfg = FinetuneConfig(a.checkpoint, a.steps, a.name, perceptual_weight=a.weight, seed=a.seed,
                         adversarial_weight=a.adv_weight, adversarial_start=a.adv_start)
    print(f"run dir: {finetune_decoder(cfg)}")
    return 0


def _train_ncp(a):
    from facevae.training.ncp import NCPConfig, train_ncp
    cfg = NCPConfig(a.spatial, a.base, a.base_prior, a.fine_prior, n_negatives=a.negatives, steps=a.steps,
                    seed=a.seed, name=a.name)
    print(f"run dir: {train_ncp(cfg)}")
    return 0


def _train_ebm(a):
    from facevae.training.ebm import load_ebm_config, train_ebm
    print(f"run dir: {train_ebm(load_ebm_config(a.config, parse_set(a.set)))}")
    return 0


def _ebm_sample(a):
    """Matched comparison: same y, same initial z. Row block 1 = no guidance (z ~ N(0,I)),
    block 2 = after ULA on U = 0.5||z||^2 + E(z,y)."""
    from torchvision.utils import save_image

    from facevae.models.energy import total_potential
    from facevae.sampling.gaussian import all_conditions
    from facevae.sampling.langevin import langevin
    from facevae.training.ebm import load_energy
    model, _ = _load_model(a.checkpoint)
    energy, meta = load_energy(a.energy)
    from facevae.training.ebm import file_sha256
    if meta["cvae_sha256"] != file_sha256(a.checkpoint):
        raise ValueError("energy model was trained on a different CVAE checkpoint")
    g = torch.Generator().manual_seed(a.seed)
    combos = all_conditions(model.cond_dim)
    y = combos[torch.arange(a.n) % len(combos)]
    z0 = torch.randn(a.n, model.latent_dim, generator=g)
    t0 = __import__("time").time()
    z, diag = langevin(lambda z, yy: total_potential(energy, z, yy), z0, y, a.steps, a.step_size, generator=g)
    secs = __import__("time").time() - t0
    with torch.no_grad():
        imgs = torch.cat([model.decode(z0, y), model.decode(z, y)])
    save_image(imgs, a.out, nrow=len(combos))
    info = {"n": a.n, "steps": a.steps, "step_size": a.step_size, "seconds": round(secs, 2),
            "z_norm_start": z0.norm(dim=1).mean().item(), "z_norm_end": z.norm(dim=1).mean().item(),
            "potential_first_last": [diag["potential"][0], diag["potential"][-1]] if diag["potential"] else None}
    Path(a.out).with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))
    return 0


def _train_clf(a):
    from facevae.evaluation.classifier import train_classifier
    print(train_classifier(a.manifest, a.attributes, a.out, steps=a.steps, dropout=a.dropout, seed=a.seed))
    return 0


def _evaluate(a):
    from facevae.evaluation.protocol import run_evaluation
    r = run_evaluation(a.checkpoint, a.classifier, a.split, a.n, a.seed, a.energy, a.langevin_steps, a.step_size,
                       flow_path=a.flow, flow_steps=a.flow_steps, guidance=a.guidance, flow_ema=not a.no_ema,
                       ms_ebm_path=a.ms_ebm, mcmc=a.mcmc, mcmc_scale=a.mcmc_scale,
                       base_checkpoint=a.base_checkpoint, base_prior=a.base_prior, base_guidance=a.base_guidance,
                       solver=a.solver, critic=a.critic, candidates=a.candidates,
                       guide=a.guide, root_checkpoint=a.root_checkpoint, root_prior=a.root_prior,
                       root_guidance=a.root_guidance)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=2))
    print(json.dumps({k: r[k] for k in ("fid", "recon", "seconds_per_image")}))
    return 0


def _scm_demo(a):
    """Stage 5B on real labels. Graph = stated hypothesis (--edges child:parent,...)."""
    from facevae.data.dataset import FaceDataset
    from facevae.models.scm import BinarySCM
    names = a.attributes
    parents = {n: [] for n in names}
    for e in a.edges:
        c, p = e.split(":")
        parents[c].append(p)
    def lab(split):
        ds = FaceDataset(a.manifest, split, names)
        return torch.tensor([[float(r.attributes[c]) for c in ds._cols] for r in ds.rows])
    tr, va = lab("train"), lab("val")
    scm = BinarySCM(names, parents).fit(tr, steps=500)
    indep = BinarySCM(names, {}).fit(tr, steps=500)

    def ll(m, d):
        tot = torch.zeros(d.shape[0])
        for v in names:
            p = m.prob(v, d).clamp(1e-6, 1 - 1e-6)
            t = d[:, names.index(v)]
            tot += t * p.log() + (1 - t) * (1 - p).log()
        return tot.mean().item()
    g = torch.Generator().manual_seed(0)
    out = {"graph_hypothesis": parents, "val_loglik_per_row": {"scm": ll(scm, va), "independent": ll(indep, va)},
           "queries": {}}
    for q in a.query:  # "target|node=value"
        tgt, cond = q.split("|")
        node, val = cond.split("=")
        ti, ni = names.index(tgt), names.index(node)
        obs = tr[tr[:, ni] == float(val)][:, ti].mean().item()
        do = scm.sample(200000, do={node: int(val)}, generator=g)[:, ti].mean().item()
        out["queries"][f"P({tgt}=1 | {node}={val})"] = round(obs, 4)
        out["queries"][f"P({tgt}=1 | do({node}={val}))"] = round(do, 4)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


def _uncertainty(a):
    """Stage 5C report: model disagreement (MC dropout, z and y fixed) vs generative diversity (z varies),
    plus calibration (ECE) of the classifier on real val images, deterministic vs MC dropout."""
    from facevae.data.dataset import FaceDataset
    from facevae.evaluation.classifier import _stack, load_classifier, predict
    from facevae.evaluation.uncertainty import dropout_active, expected_calibration_error, mc_decode
    from facevae.sampling.gaussian import all_conditions
    model, ck = _load_model(a.checkpoint)
    g = torch.Generator().manual_seed(a.seed)
    combos = all_conditions(model.cond_dim)
    y = combos[torch.arange(a.n) % len(combos)]
    z = torch.randn(a.n, model.latent_dim, generator=g)
    mean, var, _ = mc_decode(model, z, y, a.mc, generator_seed=a.seed)
    with torch.no_grad():
        div = torch.stack([model.decode(torch.randn(a.n, model.latent_dim, generator=g), y) for _ in range(a.mc)])
    out = {"mc_samples": a.mc, "n": a.n,
           "model_std_per_pixel_fixed_z_y": var.sqrt().mean().item(),
           "generative_std_per_pixel_varying_z": div.std(0, unbiased=False).mean().item()}
    clf, cck = load_classifier(a.classifier)
    ds = FaceDataset(ck["config"]["data"]["manifest"], "val", cck["attributes"], cache=True)
    x, yv = _stack(ds)
    x = x.float() / 255
    p_det = predict(clf, x)
    torch.manual_seed(a.seed)
    with dropout_active(clf), torch.no_grad():  # no_grad: without it autograd kept all activations (OOM)
        p_mc = torch.stack([torch.cat([torch.sigmoid(clf(x[i:i + 64])) for i in range(0, len(x), 64)])
                            for _ in range(a.mc)]).mean(0)
    out["classifier_ece_val"] = {n: {"deterministic": expected_calibration_error(p_det[:, k], yv[:, k]),
                                     "mc_dropout": expected_calibration_error(p_mc[:, k], yv[:, k])}
                                 for k, n in enumerate(cck["attributes"])}
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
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
    s = sub.add_parser("train-ebm", help="Stage 4: latent EBM on a frozen CVAE")
    s.add_argument("--config", required=True)
    s.add_argument("--set", action="append", default=[])
    s.set_defaults(fn=_train_ebm)
    s = sub.add_parser("train-flow", help="latent flow-matching prior (CFG + EMA) on a frozen CVAE")
    s.add_argument("--config", required=True)
    s.add_argument("--set", action="append", default=[])
    s.set_defaults(fn=_train_flow)
    s = sub.add_parser("train-ms-ebm", help="multi-scale latent EBM (denoising score matching) on a frozen CVAE")
    s.add_argument("--config", required=True)
    s.add_argument("--set", action="append", default=[])
    s.set_defaults(fn=_train_flow)
    s = sub.add_parser("finetune-decoder", help="decoder-only fine-tune: pixel NLL + VGG16 perceptual loss")
    s.add_argument("checkpoint")
    s.add_argument("--steps", type=int, required=True)
    s.add_argument("--weight", type=float, required=True, help="perceptual weight (0 = pixel-only control)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--name", default="decft")
    s.add_argument("--adv-weight", type=float, default=0.0, help="PatchGAN adversarial weight (0 = off)")
    s.add_argument("--adv-start", type=int, default=0, help="decoder steps before the discriminator starts")
    s.set_defaults(fn=_finetune_decoder)
    s = sub.add_parser("train-ncp", help="NCP critic (energy corrector) of the detail level of the two-level model")
    for x in ("spatial", "base", "base_prior", "fine_prior"):
        s.add_argument(x)
    s.add_argument("--negatives", type=int, default=10000, help="prior samples (about 0.3 s each)")
    s.add_argument("--steps", type=int, default=3000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--name", default="ncp")
    s.set_defaults(fn=_train_ncp)
    s = sub.add_parser("ebm-sample", help="matched no-guidance vs Langevin-guided samples")
    s.add_argument("checkpoint")
    s.add_argument("energy")
    s.add_argument("--n", type=int, default=32)
    s.add_argument("--steps", type=int, default=100)
    s.add_argument("--step-size", type=float, default=0.01)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_ebm_sample)
    s = sub.add_parser("train-classifier", help="Stage 6 independent attribute classifier")
    s.add_argument("--manifest", required=True)
    s.add_argument("--attributes", nargs="+", default=["Smiling", "Eyeglasses", "Young"])
    s.add_argument("--out", required=True)
    s.add_argument("--steps", type=int, default=1500)
    s.add_argument("--dropout", type=float, default=0.3)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=_train_clf)
    s = sub.add_parser("evaluate", help="Stage 6 frozen protocol for one model")
    s.add_argument("checkpoint")
    s.add_argument("--classifier", required=True)
    s.add_argument("--energy", default=None)
    s.add_argument("--langevin-steps", type=int, default=0)
    s.add_argument("--step-size", type=float, default=0.01)
    s.add_argument("--flow", default=None, help="flow.pt from train-flow (latent flow-matching prior)")
    s.add_argument("--flow-steps", type=int, default=100)
    s.add_argument("--guidance", type=float, default=1.0, help="classifier-free guidance weight (1 = none)")
    s.add_argument("--ms-ebm", default=None, help="flow.pt from train-ms-ebm; uses --flow-steps and --guidance")
    s.add_argument("--base-checkpoint", default=None, help="two-level model: vector CVAE that draws the coarse image")
    s.add_argument("--base-prior", default=None, help="multi-scale EBM (flow.pt) of the vector CVAE")
    s.add_argument("--base-guidance", type=float, default=3.0)
    s.add_argument("--solver", choices=["euler", "heun"], default="euler",
                   help="ODE solver of the fine EBM level (two-level model only); heun = 2 net calls per step")
    s.add_argument("--critic", default=None, help="critic.pt from train-ncp (two-level model only)")
    s.add_argument("--candidates", type=int, default=1, help="SIR candidates per sample with --critic")
    s.add_argument("--guide", default=None, help="weaker detail EBM (flow.pt): autoguidance with weight --guidance")
    s.add_argument("--root-checkpoint", default=None,
                   help="three levels: vector CVAE; then --base-checkpoint/--base-prior are level 2 (CVAE, detail EBM)")
    s.add_argument("--root-prior", default=None, help="three levels: multi-scale EBM of the vector CVAE")
    s.add_argument("--root-guidance", type=float, default=3.0)
    s.add_argument("--mcmc", type=int, default=0, help="MALA steps per noise level (ms-ebm only)")
    s.add_argument("--mcmc-scale", type=float, default=0.2)
    s.add_argument("--no-ema", action="store_true", help="use raw flow weights, not EMA")
    s.add_argument("--split", default="val", choices=["val", "test"])
    s.add_argument("--n", type=int, default=2000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_evaluate)
    s = sub.add_parser("scm-demo", help="Stage 5B attribute SCM with a hypothesised graph")
    s.add_argument("--manifest", required=True)
    s.add_argument("--attributes", nargs="+", default=["Smiling", "Eyeglasses", "Young"])
    s.add_argument("--edges", nargs="*", default=["Eyeglasses:Young", "Smiling:Young"], help="child:parent")
    s.add_argument("--query", nargs="*", default=["Young|Eyeglasses=1", "Eyeglasses|Young=0"])
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_scm_demo)
    s = sub.add_parser("uncertainty", help="Stage 5C MC dropout report")
    s.add_argument("checkpoint")
    s.add_argument("--classifier", required=True)
    s.add_argument("--n", type=int, default=64)
    s.add_argument("--mc", type=int, default=20)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_uncertainty)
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
    torch.set_num_threads(int(os.environ.get("FACEVAE_THREADS", os.cpu_count() or 1)))  # lower it when runs share the CPU
    a = build_parser().parse_args(argv)
    return a.fn(a)


def entry():
    sys.exit(main())


if __name__ == "__main__":
    entry()
