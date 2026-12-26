"""Stage 6: frozen evaluation protocol (see docs/evaluation_protocol.md).

For one generator checkpoint (optionally + energy model):
  * reconstruction: posterior-mean MSE per pixel value, and stochastic -ELBO terms (fixed noise), on `split`
  * FID: n generated vs all real images of `split` (pytorch-fid InceptionV3, see fid.py)
  * conditional models: y = labels of the first n images of `split` (matched attribute distribution);
    attribute fidelity from the independent classifier; single-attribute flip sweeps with fixed z
  * cost: seconds per generated image
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from facevae.data.dataset import FaceDataset
from facevae.data.manifest import manifest_sha256
from facevae.evaluation.classifier import attribute_metrics, load_classifier, predict
from facevae.evaluation.diagnostics import evaluate, high_frequency_energy
from facevae.evaluation.fid import fid_from_features, inception_features

BATCH = 100  # images per sampling / decoding batch. Bounds RAM only: every sample is independent of its batch.


def generate(model, z0, y, energy=None, steps: int = 0, step_size: float = 0.01, generator=None, flow=None):
    """flow: optional (VelocityNet, ode_steps, guidance) or a callable (z0, y) -> z; applied before decoding."""
    if flow is not None:
        from facevae.models.flow import sample_flow
        z0 = flow(z0, y) if callable(flow) else sample_flow(flow[0], z0, y, flow[1], flow[2])
    if energy is not None and steps > 0:
        from facevae.models.energy import total_potential
        from facevae.sampling.langevin import langevin
        z0, _ = langevin(lambda z, yy: total_potential(energy, z, yy), z0, y, steps, step_size,
                         generator=generator, record=False)
    with torch.no_grad():
        return torch.cat([model.decode(z0[i:i + BATCH], None if y is None else y[i:i + BATCH])
                          for i in range(0, len(z0), BATCH)])


def multiscale_prior(net, steps=100, guidance=1.0, mcmc=0, step_scale=0.2, seed=0):
    """Callable prior for `generate`. The noise seed is fixed, so flip sweeps use the same noise for y = 0 and 1."""
    from facevae.models.multiscale_energy import sample_multiscale

    def prior(z0, y):
        z, prior.info = sample_multiscale(net, z0, y, steps, guidance, mcmc, step_scale, seed)
        return z
    prior.info = {}
    return prior


def cascade_prior(fine_path, base_checkpoint, base_prior, steps=100, guidance=1.0, base_guidance=3.0, seed=0,
                  solver="euler", critic=None, candidates=1, guide=None, base_flow=None,
                  fine_ema=True):
    """Two-level prior: noise -> vector latent (multi-scale EBM) -> coarse image -> spatial latent given that image.
    The coarse noise has a fixed seed, so flip sweeps compare the same coarse noise. solver: fine EBM level only.
    critic (NCP, facevae.training.ncp): draw `candidates` full samples per row, keep one by SIR with weights exp(-E).
    Candidate 0 uses the given noise, so candidates = 1 gives the plain prior.
    guide (energy fine level only): a weaker detail EBM on the same CVAE; autoguidance with weight `guidance`
    (e_bad + w (e_good - e_bad)) replaces classifier-free guidance.
    base_flow: a callable prior of base_checkpoint (e.g. another cascade_prior) instead of the multi-scale EBM
    base_prior; this stacks a third level on the two-level model.
    fine_ema=False: raw (non-EMA) weights for the fine net and the guide net; the base prior keeps EMA."""
    if candidates < 1:
        raise ValueError("candidates must be >= 1")
    from facevae.cli import _load_model
    from facevae.models.flow import sample_flow
    from facevae.models.multiscale_energy import WithContext, sample_multiscale
    from facevae.training.flow import load_flow
    from facevae.training.multiscale_ebm import load_multiscale
    base, bck = _load_model(base_checkpoint)
    energy = torch.load(fine_path, map_location="cpu", weights_only=True)["config"].get("kind") == "energy"
    net, meta = (load_multiscale if energy else load_flow)(fine_path, fine_ema)
    check_flow_matches({"cvae_sha256": meta["base_sha256"]}, base_checkpoint, bck)
    if guide is not None:
        from facevae.models.multiscale_energy import Autoguided
        gnet, gmeta = load_multiscale(guide, fine_ema)
        if (gmeta.get("cvae_sha256"), gmeta.get("base_sha256")) != (meta["cvae_sha256"], meta["base_sha256"]):
            raise ValueError("guide net belongs to other checkpoints")
        net, guidance = Autoguided(net, gnet, guidance), 1.0
    if base_flow is None:
        bnet, bmeta = load_multiscale(base_prior)
        check_flow_matches(bmeta, base_checkpoint, bck)
        base_flow = multiscale_prior(bnet, 100, base_guidance)
    else:
        check_flow_matches({"cvae_sha256": base_flow.fine_sha}, base_checkpoint, bck)
    if critic is not None:
        from facevae.models.ncp import effective_sample_size, sir_select
        from facevae.training.ebm import file_sha256
        from facevae.training.ncp import load_critic
        critic, cmeta = load_critic(critic)
        if cmeta["cvae_sha256"] != meta["cvae_sha256"] or cmeta["base_sha256"] != file_sha256(base_checkpoint):
            raise ValueError("critic belongs to other checkpoints")
    k = candidates if critic is not None else 1

    def prior(z0, y):
        n = len(z0)
        if k > 1:  # candidate-major rows: row j + c*n is candidate c of row j
            extra = torch.randn((k - 1) * n, z0.shape[1], generator=torch.Generator().manual_seed(seed + 202))
            z0, y = torch.cat([z0, extra]), y.repeat(k, 1)
        zb = torch.randn(len(z0), base.latent_dim, generator=torch.Generator().manual_seed(seed + 101))
        coarse = generate(base, zb, y, flow=base_flow)
        out = []
        for i in range(0, len(z0), BATCH):
            f, zz, yy = WithContext(net, coarse[i:i + BATCH]), z0[i:i + BATCH], y[i:i + BATCH]
            out.append(sample_multiscale(f, zz, yy, steps, guidance, solver=solver)[0] if energy
                       else sample_flow(f, zz, yy, steps, guidance))
        z = torch.cat(out)
        if k > 1:
            with torch.no_grad():
                e = torch.cat([critic(z[i:i + BATCH], coarse[i:i + BATCH], y[i:i + BATCH])
                               for i in range(0, len(z), BATCH)]).view(k, n)
            pick = sir_select(e, torch.Generator().manual_seed(seed + 303)) * n + torch.arange(n)
            prior.info["sir_ess"] = effective_sample_size(e).item()
            z, coarse = z[pick], coarse[pick]
        prior.coarse = coarse
        return z
    prior.info = {} if guide is None else {"guide": str(guide)}
    if not fine_ema:
        prior.info["fine_ema"] = False
    prior.fine_sha = meta["cvae_sha256"]
    return prior


def check_flow_matches(flow_meta: dict, checkpoint, ck: dict) -> None:
    """The flow must be fitted on this checkpoint, or on the parent that shares its frozen encoder."""
    from facevae.training.ebm import file_sha256
    if flow_meta["cvae_sha256"] not in (file_sha256(checkpoint), ck.get("extra", {}).get("latent_parent_sha256")):
        raise ValueError("flow model belongs to another checkpoint")


def real_features(manifest, split, cache_dir) -> np.ndarray:
    key = f"inception_{manifest_sha256(manifest)[:16]}_{split}.npy"
    p = Path(cache_dir) / key
    if p.is_file():
        return np.load(p)
    ds = FaceDataset(manifest, split, [], cache=True)
    x = next(iter(DataLoader(ds, batch_size=len(ds), shuffle=False)))["image"]
    f = inception_features(x)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, f)
    return f


def flip_sweeps(model, clf, z, y_base, names, energy=None, steps=0, step_size=0.01, seed=0, flow=None):
    """For each attribute k: same z (and same Langevin noise), y_k forced 0 then 1, others from y_base.
    success_k = mean[ pred_k(y_k=1) == 1 and pred_k(y_k=0) == 0 ];
    unintended_k = mean over other attributes j of P(pred_j differs between the two images)."""
    out = {}
    for k, n in enumerate(names):
        y0, y1 = y_base.clone(), y_base.clone()
        y0[:, k], y1[:, k] = 0.0, 1.0
        x0 = generate(model, z, y0, energy, steps, step_size, torch.Generator().manual_seed(seed), flow)
        x1 = generate(model, z, y1, energy, steps, step_size, torch.Generator().manual_seed(seed), flow)
        p0, p1 = (predict(clf, x0) >= 0.5).float(), (predict(clf, x1) >= 0.5).float()
        others = [j for j in range(len(names)) if j != k]
        out[n] = {"flip_success": ((p1[:, k] == 1) & (p0[:, k] == 0)).float().mean().item(),
                  "unintended_change": (p0[:, others] != p1[:, others]).float().mean().item()}
    return out


def run_evaluation(checkpoint, classifier, split="val", n=2000, seed=0, energy_path=None, langevin_steps=0,
                   step_size=0.01, cache_dir="artifacts/eval_cache", n_sweep=500, flow_path=None, flow_steps=100,
                   guidance=1.0, flow_ema=True, ms_ebm_path=None, mcmc=0, mcmc_scale=0.2,
                   base_checkpoint=None, base_prior=None, base_guidance=3.0, solver="euler", critic=None,
                   candidates=1, guide=None, root_checkpoint=None, root_prior=None, root_guidance=3.0) -> dict:
    """root_checkpoint / root_prior (three levels): the vector CVAE and its EBM. base_prior is then the level-2
    detail EBM (50 Euler steps, guidance base_guidance) and the fine prior is level 3."""
    from facevae.cli import _load_model
    model, ck = _load_model(checkpoint)
    data = ck["config"]["data"]
    names = data["attributes"]
    energy = None
    if energy_path:
        from facevae.training.ebm import file_sha256, load_energy
        energy, meta = load_energy(energy_path)
        if meta["cvae_sha256"] not in (file_sha256(checkpoint), ck.get("extra", {}).get("latent_parent_sha256")):
            raise ValueError("energy model belongs to another checkpoint")
    flow = None
    if base_checkpoint:
        fine = ms_ebm_path or flow_path
        mid = None
        if root_checkpoint:  # seed + 1: level 2 must not reuse the level-3 noise seeds
            mid = cascade_prior(base_prior, root_checkpoint, root_prior, 50, base_guidance, root_guidance, seed + 1)
        flow = cascade_prior(fine, base_checkpoint, base_prior, flow_steps, guidance, base_guidance, seed, solver,
                             critic, candidates, guide, mid, flow_ema)
        check_flow_matches({"cvae_sha256": flow.fine_sha}, checkpoint, ck)
        ms_ebm_path = flow_path = None
        res_prior = {"fine_prior": str(fine), "base_checkpoint": str(base_checkpoint), "base_prior": str(base_prior),
                     "base_guidance": base_guidance, "solver": solver,
                     "critic": str(critic) if critic else None, "candidates": candidates if critic else 1,
                     "guide": str(guide) if guide else None,
                     "root_checkpoint": str(root_checkpoint) if root_checkpoint else None,
                     "root_prior": str(root_prior) if root_prior else None, "root_guidance": root_guidance}
    if ms_ebm_path:
        if flow_path or energy_path:
            raise ValueError("use one prior: --ms-ebm, --flow or --energy")
        from facevae.training.multiscale_ebm import load_multiscale
        net, meta = load_multiscale(ms_ebm_path, flow_ema)
        check_flow_matches(meta, checkpoint, ck)
        flow = multiscale_prior(net, flow_steps, guidance, mcmc, mcmc_scale, seed)
    if flow_path:
        from facevae.training.flow import load_flow
        net, meta = load_flow(flow_path, flow_ema)
        check_flow_matches(meta, checkpoint, ck)
        flow = (net, flow_steps, guidance)
    ds = FaceDataset(data["manifest"], split, names, cache=True)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    rec = evaluate(model, loader, ck["config"]["loss"]["beta"], ck["config"]["loss"]["obs_std"], "cpu")
    res = {"checkpoint": str(checkpoint), "energy": str(energy_path) if energy_path else None, "split": split,
           "n_generated": n, "seed": seed, "langevin_steps": langevin_steps if energy is not None else 0,
           "step_size": step_size, "flow": str(flow_path) if flow_path else None,
           "flow_steps": flow_steps if flow else 0, "guidance": guidance if flow else None, "flow_ema": flow_ema,
           "ms_ebm": str(ms_ebm_path) if ms_ebm_path else None, "mcmc": mcmc, "mcmc_scale": mcmc_scale,
           "params_generator": sum(p.numel() for p in model.parameters()),
           "manifest_sha256": manifest_sha256(data["manifest"]),
           "recon": {k: rec[k] for k in ("loss", "recon_nll", "kl", "mse_pixel_posterior_mean", "active_units")}}
    if base_checkpoint:
        res.update(res_prior)
    g = torch.Generator().manual_seed(seed)
    z0 = torch.randn(n, model.latent_dim, generator=g)
    y = None
    if model.cond_dim:
        ys = next(iter(DataLoader(ds, batch_size=len(ds), shuffle=False)))["attributes"]
        y = ys[torch.arange(n) % len(ys)]
    t0 = time.time()
    x = generate(model, z0, y, energy, langevin_steps, step_size, g, flow)
    res["seconds_per_image"] = (time.time() - t0) / n
    res["mala_accept"] = flow.info.get("accept") if ms_ebm_path else None
    if base_checkpoint and critic:
        res["sir_ess"] = flow.info.get("sir_ess")  # effective candidates per sample, main samples
    res["fid"] = fid_from_features(inception_features(x), real_features(data["manifest"], split, cache_dir))
    res["fid_reference_n"] = len(ds)
    res["hf_energy"] = high_frequency_energy(x)
    if model.cond_dim:
        clf, _ = load_classifier(classifier)
        res["attribute_fidelity"] = attribute_metrics(predict(clf, x), y, names)
        res["flip_sweeps"] = flip_sweeps(model, clf, z0[:n_sweep], y[:n_sweep], names, energy, langevin_steps,
                                         step_size, seed, flow)
    return res
