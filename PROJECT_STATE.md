# Project state

Updated: 2026-12-17.

## Milestone
All stages 0–6 implemented, trained and evaluated once on real CelebA-HQ 64 (CPU pilot budget, ONE seed).
Software is complete for the requested modules. Research conclusions are pilot-level (see Limits).
Results: `docs/evidence/stage1_2_real.md`, `docs/evidence/stage3_6.md`. Lessons: `docs/lecciones/`.

## Environment (verified)
Fedora PC · i5-1135G7 (4 cores / 8 threads) · 7.5 GB RAM · no GPU · Python 3.13 venv `.venv`
(system 3.15 too new for torch) · torch 2.16.0+cpu · pytorch-fid 0.3.0 (`--no-deps`) + scipy.
Git remote uses SSH. **The owner pushes; agents commit locally only.**

## Data
`data/celebahq64/manifest.csv` (29,992 rows, sha256 `ec6d4406…56b2c3`): CelebAMask-HQ images (HF mirror) +
CelebA labels/identities (HF mirror), identity-disjoint split 24,184 / 2,955 / 2,853, 8 cross-split duplicates
removed. Decision: `docs/decisions/0003-data-source-and-dedupe.md`.

## Verified commands
- `.venv/bin/python -m pytest -q` → 67 passed, ≈ 12 s.
- Train: `python -m facevae.cli train --config configs/<beta1|beta2|beta4|cvae|cvae_routed|cvae_wide|cvae_dropout>.yaml`
  (3,000 steps ≈ 10–12 min alone on this CPU).
- EBM: `train-ebm --config configs/ebm.yaml --set cvae_checkpoint=<cvae run>/checkpoint.pt` (≈ 3 min, 2 threads).
- Classifier: `train-classifier --manifest data/celebahq64/manifest.csv --out artifacts/classifier --steps 1200` (≈ 17 min).
- Eval: `scripts/run_eval_val_ebm.sh` (val, EBM steps), `scripts/run_eval_test.sh` (test, all 8 models),
  `scripts/ablation_table.py`, `uncertainty`, `scm-demo`, `traverse`, `ebm-sample`.
- Run dirs: `artifacts/runs/{beta1_vae-…37bcfb, beta2_vae-…3ccc3a, beta4_vae-…27a0c1, cvae-…e643b2,
  ebm-…862375, cvae_routed-…3f867d, cvae_wide-…a8a05d, cvae_dropout-…43b779}`.

## Key results (test, FID with 2,000 samples)
VAE 348 · β=4 269 · CVAE 303 · **CVAE + EBM (300 ULA steps) 202** · routing 303 · wide control 296 · dropout 326.
EBM also doubles Smiling flip success (0.23 → 0.45). Routing is a negative result. Eyeglasses control fails.
**3 seeds (CVAE vs CVAE + EBM):** FID 326.7 ± 20.7 → 215.0 ± 11.9; paired change −112 ± 10 on every seed.
Smiling flip 0.23 ± 0.04 → 0.44 ± 0.02. Runs: `cvae_s{1,2}-*`, `ebm_s{1,2}-*`.
**Follow-ups (3 seeds):** routing + load-balance penalty FID 331 ± 19 (experts averaged, not specialised);
capacity-matched wide decoder 294 ± 6 (best non-EBM). Routing stays a negative result.
**Eyeglasses:** decoder cannot draw glasses (11 % in reconstructions). y at every layer: no change.
Oversampling glasses 5×: reconstruction 29 %, flip 0.01 → 0.06 (1 seed). Still poor.
**Next step (1 seed unless stated):** oversampled CVAE with 6,000 steps: FID 232, glasses flip 0.15, Smiling 0.42.
σ = 0.05 is worse (FID 333). EBM on the wide decoder (3 seeds): 294 ± 6 → 191 ± 4.
**Best model (3 seeds): oversampled 6,000-step CVAE + EBM: FID 146.6 ± 1.4, Smiling flip 0.66 ± 0.05, joint acc 0.41 ± 0.01.**
Without EBM: FID 233.9 ± 2.3. EBM lowers glasses flip on every seed (0.17 → 0.12).
Wide decoder, same recipe (1 seed): FID 230 → 143 with EBM, joint acc 0.43.
**New best (3 seeds): same decoder + latent flow-matching prior + CFG (w = 3): FID 88.5 ± 0.1, joint acc 0.79,
glasses flip 0.85** (EBM: 146.6, 0.41, 0.12). Inspired by LSGM / LDM; see `docs/sota_comparison.md`.
Cost: when glasses switch, other attributes change more (0.29). No memorization found.

## Limits
- Three seeds only for CVAE and CVAE + EBM; one seed for the rest. Seed sd ≈ 21 FID, so single-seed gaps < ~40 FID are noise.
- 3,000 steps per model (≈ 8 epochs); FID from 2,000 samples is biased upward.
- Classifier trained here (no pretrained CelebA classifier); Young is weak (bal. acc 0.80).
- EBM: train chains 30 steps, sampling 300 steps; no replay buffer.
- SCM graph is a hypothesis.

## Resource rules (learned)
- Keep peak RAM < 5.5 GB: one heavy job at a time; images as uint8; `torch.no_grad()` in every inference loop.
- `FACEVAE_THREADS=<n>` when two jobs share the CPU.

## Next tasks (need a decision on budget)
1. Sharper decoder (the main SOTA gap now): perceptual or adversarial loss; needs a decision on downloads.
2. Flow prior on the wide decoder; fewer ODE steps; a lower w to cut unintended changes.
2. Glasses: perceptual loss (needs a pretrained net download) or a higher-resolution decoder.
3. EBM with longer training chains or a replay buffer.
