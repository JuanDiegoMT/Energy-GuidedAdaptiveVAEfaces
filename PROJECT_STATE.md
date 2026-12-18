# Project state

Updated: 2026-12-18.

## Milestone
**Requested work finished.** Stages 0–6, seed replication, SOTA comparison, flow prior, perceptual-loss test and multi-scale EBM are done.
Read `docs/RESULTS.md` first (best model, table, limits, how to reproduce).
Details: `docs/evidence/stage1_2_real.md`, `docs/evidence/stage3_6.md`, `docs/sota_comparison.md`. Lessons: `docs/lecciones/`.

## Environment (verified)
Fedora PC · i5-1135G7 (4 cores / 8 threads) · 7.5 GB RAM · no GPU · Python 3.13 venv `.venv`
(system 3.15 too new for torch) · torch 2.16.0+cpu · pytorch-fid 0.3.0 (`--no-deps`) + scipy.
Git remote uses SSH. **The owner pushes; agents commit locally only.**

## Data
`data/celebahq64/manifest.csv` (29,992 rows, sha256 `ec6d4406…56b2c3`): CelebAMask-HQ images (HF mirror) +
CelebA labels/identities (HF mirror), identity-disjoint split 24,184 / 2,955 / 2,853, 8 cross-split duplicates
removed. Decision: `docs/decisions/0003-data-source-and-dedupe.md`.

## Verified commands
- `.venv/bin/python -m pytest -q` → 84 passed, ≈ 18 s.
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

## Optional next ideas (not started)
1. Spatial latent (for example 8×8×4) + small flow model: the most likely way to reduce blur.
2. Resize-convolution decoder, then retry the perceptual loss; adversarial loss.
3. Lower guidance for glasses only, to reduce unintended changes.
