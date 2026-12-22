# Project state

Updated: 2026-12-21.

## Milestone
Stages 0–6, seeds, SOTA comparison, flow prior, perceptual loss and multi-scale EBM are finished (3 seeds: FID 84.4).
**In progress: two-level latent model (spatial latent, sharper faces). Detail EBM, val, 3 seeds: FID 54.4 ± 0.8 (w = 2).** Read `docs/RESULTS.md` first.
Details: `docs/evidence/stage1_2_real.md`, `docs/evidence/stage3_6.md` (last section), `docs/sota_comparison.md`. Lessons: `docs/lecciones/`.

### Resume here
Detail EBM (10,000 steps), val, 3 seeds: w = 1 → 54.5 ± 0.8, w = 2 → 54.4 ± 0.8 (joint label acc 0.83 vs 0.85).
Summary: `artifacts/eval/cascade_ebm_val_seeds_summary.json`. Script for new seeds: `scripts/run_cascade_seeds.sh`.
Heun sampler / 100 steps: no gain (seed 0, val: 56.1–57.0 vs 55.4); keep Euler, 50 steps.
**Spatial decoder fine-tune, VGG16 (3000) + PatchGAN (0.5), 2,000 steps: seed 0 val FID 39.8 (was 55.4), limit 27.2.**
Pixel-only control 49.6, PatchGAN only 52.8. **3 seeds, val: FID 41.4 ± 1.3 (was 54.4 ± 0.8), limit 29.0 ± 1.7.**
Command: `scripts/run_decft_spatial.sh <S> val 2000 3000:0.5` (≈ 2.5 h per seed). Test split not run.
Seed 0, 6,000 steps, adv 1.0, discriminator from step 500: FID 37.1, limit 25.1, joint 0.84 (seed 0 only).
Losses got a little worse after step 4,000 (the fine-tune saves only the last step). Next: seeds 1 and 2 with this setting,
or separate the two changes (steps vs adversarial weight); test split.
Next FID ideas from the web (owner's list of 5, 2026-12-21): autoguidance, longer/bigger detail EBM,
LPIPS + PatchGAN decoder, DiffuseVAE-style pixel refiner (GPU).
1. Choose w (suggestion: w = 2, same FID, better label control). Then one test run per seed (≈ 25 min each):
   `FACEVAE_THREADS=4 scripts/run_cascade.sh <S> test 10000 ebm:2`.
2. Grid: `scripts/compare_cascade.py`. Update RESULTS.md main table if test confirms. Commit locally, owner pushes.

## Environment (verified)
Fedora PC · i5-1135G7 (4 cores / 8 threads) · 7.5 GB RAM · no GPU · Python 3.13 venv `.venv`
(system 3.15 too new for torch) · torch 2.16.0+cpu · pytorch-fid 0.3.0 (`--no-deps`) + scipy.
Git remote uses SSH. **The owner pushes; agents commit locally only.**

## Data
`data/celebahq64/manifest.csv` (29,992 rows, sha256 `ec6d4406…56b2c3`): CelebAMask-HQ images (HF mirror) +
CelebA labels/identities (HF mirror), identity-disjoint split 24,184 / 2,955 / 2,853, 8 cross-split duplicates
removed. Decision: `docs/decisions/0003-data-source-and-dedupe.md`.

## Verified commands
- `.venv/bin/python -m pytest -q` → 105 passed, ≈ 20 s (alone; slower while a training runs).
- Train: `python -m facevae.cli train --config configs/<beta1|beta2|beta4|cvae|cvae_routed|cvae_wide|cvae_dropout>.yaml`
  (3,000 steps ≈ 10–12 min alone on this CPU).
- EBM: `train-ebm --config configs/ebm.yaml --set cvae_checkpoint=<cvae run>/checkpoint.pt` (≈ 3 min, 2 threads).
- Classifier: `train-classifier --manifest data/celebahq64/manifest.csv --out artifacts/classifier --steps 1200` (≈ 17 min).
- Multi-scale EBM: `train-ms-ebm --config configs/ms_ebm.yaml --set cvae_checkpoint=…` (≈ 11 min); `scripts/run_ms_ebm.sh`.
- Flow prior: `train-flow --config configs/flow.yaml --set cvae_checkpoint=…` (≈ 6–8 min). Decoder fine-tune: `scripts/run_decft.sh`.
- Eval: `scripts/run_eval_val_ebm.sh` (val, EBM steps), `scripts/run_eval_test.sh` (test, all 8 models),
  `scripts/ablation_table.py`, `uncertainty`, `scm-demo`, `traverse`, `ebm-sample`.
- Run dirs: `artifacts/runs/{beta1_vae-…37bcfb, beta2_vae-…3ccc3a, beta4_vae-…27a0c1, cvae-…e643b2,
  ebm-…862375, cvae_routed-…3f867d, cvae_wide-…a8a05d, cvae_dropout-…43b779}`.

## Key results (test, FID with 2,000 samples, 3 seeds)
CVAE 3,000 steps 326.7 → oversampled 6,000 steps 233.9 → + EBM 146.6 → flow prior + CFG instead of EBM 88.5 →
+ decoder fine-tune 84.9 ± 0.9. **Multi-scale EBM instead of the flow: 84.4 ± 0.8 (best, tied with the flow)**,
joint acc 0.81, glasses flip 0.84. Old EBM with the same decoder: 144.5 ± 4.0. Real-vs-real floor: 10.6.
Latents of real faces with this decoder: 82.5, so the decoder is the limit now, not the prior.
Negative results: adaptive routing, σ = 0.05, y at every layer, VGG16 perceptual loss (sharper, FID 91.1, 1 seed).

## Limits
- Images are blurry (Laplacian energy 0.003 vs 0.028 for real faces).
- Switching glasses also changes another predicted label in 30 % of cases.
- FID from 2,000 samples is not comparable with published values. Label metrics use our own classifier.
- Guidance and loss weight were selected on val with seed 0. Several models were evaluated on test.
- The SCM graph is a hypothesis.

## Resource rules (learned)
- Keep peak RAM < 5.5 GB: one heavy job at a time; images as uint8; `torch.no_grad()` in every inference loop.
- `FACEVAE_THREADS=<n>` when two jobs share the CPU.
- Sampling with guidance w != 1 keeps two gradient graphs: batches of 500 were killed by the OOM killer (4 GB + 2 GB swap).
  `protocol.BATCH = 100` now: peak 1.6 GB, same samples.

## Optional next ideas (not started)
1. Larger adversarial / perceptual weights or more fine-tune steps (only one setting tried).
2. Longer training of the detail level; resolution of the remaining face defects.
3. Lower guidance for glasses only, to reduce unintended changes.
