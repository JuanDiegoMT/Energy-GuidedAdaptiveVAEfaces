# Final results (2026-12-18)

## Best model
A conditional VAE (64-D latent; labels Smiling, Eyeglasses, Young) with a **latent energy-based prior**:
1. CVAE, 6,000 steps, rows with eyeglasses repeated 5× (`configs/cvae_glasses_long.yaml`).
2. Multi-scale latent EBM on the frozen latent space: U = ½‖z‖² + (a/s)·e(z, θ, y) (`configs/ms_ebm.yaml`).
3. Decoder-only fine-tune, 2,000 more steps, pixel loss, lower learning rate (2e-4). The encoder is frozen, so the prior stays valid.

Sampling: noise → 100 steps along the energy gradient with guidance w = 3 → decoder. About 0.004 s per image on CPU.
A flow-matching prior (`configs/flow.yaml`) gives the **same quality** (84.9 vs 84.4; the difference is noise).

## Main table (test split, FID with 2,000 samples, mean ± sd over 3 training seeds)
| model | FID ↓ | joint label accuracy ↑ | Smiling flip ↑ | glasses flip ↑ | Young flip ↑ |
|---|---|---|---|---|---|
| CVAE, 3,000 steps | 326.7 ± 20.7 | 0.24 | 0.22 | 0.02 | — |
| CVAE, oversampled, 6,000 steps | 233.9 ± 2.3 | 0.29 | 0.45 | 0.17 | 0.11 |
| + latent EBM (300 Langevin steps) | 146.6 ± 1.4 | 0.41 | 0.66 | 0.12 | 0.16 |
| + latent flow prior, w = 3 (instead of the EBM) | 88.5 ± 0.1 | 0.79 | 0.97 | 0.85 | 0.71 |
| flow prior + decoder fine-tune | 84.9 ± 0.9 (85.6, 83.9, 85.1) | 0.83 ± 0.01 | 0.97 | 0.84 ± 0.04 | 0.75 |
| old EBM + decoder fine-tune | 144.5 ± 4.0 | 0.44 | 0.68 | 0.14 | 0.18 |
| **multi-scale EBM, w = 3, + decoder fine-tune** | **84.4 ± 0.8** (85.3, 84.1, 83.7) | 0.81 ± 0.01 | 0.97 | 0.84 ± 0.01 | 0.71 |
| **two levels: + spatial detail EBM (w = 2) + 6,000-step VGG16/PatchGAN decoder** | **40.2 ± 1.7** (38.3, 41.5, 40.9) | **0.85 ± 0.02** | 0.94 | 0.95 | 0.79 |
| **… + autoguidance of the detail EBM (weak copy, w = 1.5) instead of classifier-free w = 2** | **38.5 ± 1.9** (36.9, 40.6, 37.9) | **0.86** | 0.93 | 0.94 | 0.78 |
| latents of real test faces, same decoder (reference) | 82.5 ± 1.6 | — | — | — | — |
| latents of real test faces, 6,000-step spatial decoder (limit of the best model) | 26.2 ± 1.9 (24.1, 27.8, 26.6) | — | — | — | — |
| real val faces vs test (floor) | 10.6 | — | — | — | — |

Full ablations: `docs/evidence/stage3_6.md`. Published models: `docs/sota_comparison.md`.

## Two-level model with a spatial latent (best model; val and test with 3 seeds)
Level 1: the model above draws a coarse face. Level 2: a 16×16×4 latent adds detail, given that face.

**Detail level = EBM, 10,000 steps, val split, 3 seeds (mean ± sd):**
| guidance w | FID val ↓ (seeds 0, 1, 2) | joint label accuracy ↑ | glasses flip ↑ | glasses: other label changes ↓ | s / image |
|---|---|---|---|---|---|
| 1 | 54.5 ± 0.8 (55.4, 54.1, 54.0) | 0.83 ± 0.00 | 0.90 | 0.30 | 0.17 |
| **2** | **54.4 ± 0.8** (55.4, 54.2, 53.7) | **0.85 ± 0.01** | 0.91 | 0.27 | 0.31 |

- w does not change the FID (difference 0.1, much smaller than the seed sd). w = 2 controls the labels a little better.
- Summary file: `artifacts/eval/cascade_ebm_val_seeds_summary.json`.
- A 2nd-order Heun sampler or 100 steps did not help (seed 0: FID 56.1–57.0 vs 55.4). Details: `docs/evidence/stage3_6.md`.

**Decoder fine-tune of the spatial CVAE (encoder frozen, same detail EBM), seed 0, val, w = 2 (2026-12-22):**
| decoder | decoder limit ↓ | FID val ↓ | joint acc |
|---|---|---|---|
| original | 37.7 | 55.4 | 0.85 |
| + 2,000 pixel-only steps (control) | 33.9 | 49.6 | 0.84 |
| + PatchGAN (adv 0.5) | 38.5 | 52.8 | 0.81 |
| **+ VGG16 perceptual (3000) + PatchGAN (adv 0.5)** | **27.2** | **39.8** | **0.85** |
- VGG16 + PatchGAN lowers the FID by 15.6 (−28 %). PatchGAN alone is worse than the control.

**Same VGG16 + PatchGAN decoder, 3 seeds, val, w = 2 (mean ± sd):**
| decoder | FID val ↓ (seeds 0, 1, 2) | decoder limit ↓ | joint acc ↑ | glasses flip / unintended |
|---|---|---|---|---|
| original | 54.4 ± 0.8 (55.4, 54.2, 53.7) | — | 0.85 | 0.91 / 0.27 |
| **VGG16 + PatchGAN** | **41.4 ± 1.3** (39.8, 42.3, 41.9) | 29.0 ± 1.7 (27.2, 30.4, 29.4) | **0.85 ± 0.01** | 0.95 / 0.25 |
- The gain holds on every seed: −13.0 on average (−24 %). Summary: `artifacts/eval/decft_spatial_val_seeds_summary.json`.

**Longer decoder fine-tune, seed 0, val, w = 2:** 6,000 steps, VGG16 3000, PatchGAN weight 1.0 from step 500:
FID **37.1** (2,000 steps: 39.8; original: 55.4), decoder limit 25.1 (27.2), joint acc 0.84 (0.85).
Steps and adversarial weight changed together.

**Best model: 6,000-step decoder, 3 seeds, val, w = 2 (mean ± sd):**
| decoder | FID val ↓ (seeds 0, 1, 2) | decoder limit ↓ | joint acc ↑ |
|---|---|---|---|
| original | 54.4 ± 0.8 | — | 0.85 |
| 2,000 steps, adv 0.5 | 41.4 ± 1.3 (39.8, 42.3, 41.9) | 29.0 ± 1.7 | 0.85 ± 0.01 |
| **6,000 steps, adv 1.0, from step 500** | **39.1 ± 1.7** (37.1, 39.9, 40.2) | **26.9 ± 1.8** | **0.85 ± 0.01** |
- Every seed improves again (−2.7, −2.5, −1.7). Summary: `artifacts/eval/decft_spatial_n6000_val_seeds_summary.json`.
- **Test split, 3 seeds (2026-12-23): FID 40.2 ± 1.7** (38.3, 41.5, 40.9), limit 26.2 ± 1.9, joint acc 0.85 ± 0.02.
  Val and test agree (39.1 vs 40.2). Summary: `artifacts/eval/decft_spatial_n6000_test_seeds_summary.json`.
  Command: `ADV_START=500 scripts/run_decft_spatial.sh <seed> test 6000 3000:1.0` (checkpoints are reused).
- **Autoguidance** (guide the detail EBM with a weaker copy: hidden 64, 2,000 steps), 3 seeds, val:
  w = 1.5 → **FID 37.1 ± 1.9** (35.4, 39.1, 36.9), joint acc 0.87; classifier-free w = 2: 39.1 ± 1.7, 0.85.
  Better on every seed; 0.24 s / image (0.29). **Test, 3 seeds: 38.5 ± 1.9** (36.9, 40.6, 37.9) vs 40.2 ± 1.7.
  `scripts/run_autoguide.sh <seed> <split> <w>`.
- **Third latent level (32×32×2)**, seed 0, val: decoder limit 22.2 (better), but three-level FID 45.3 (w = 1) and
  45.5 (w = 2) vs 37.1 for two levels. Level 3 copies the level-2 face and adds no detail. Not kept.
- An NCP energy corrector (latent critic + SIR over 4 candidates) did not help: seed 0 FID 38.5 vs 37.1, labels
  worse, 5× slower. Details: `docs/evidence/stage3_6.md`.
Command: `ADV_START=500 scripts/run_decft_spatial.sh 0 val 6000 3000:1.0`.
- Command: `scripts/run_decft_spatial.sh <seed> val 2000 3000:0.5`.

Seed 0 only, for comparison with the other priors:
| seed 0 | FID val ↓ | FID test ↓ | joint label accuracy (test) | glasses flip (test) |
|---|---|---|---|---|
| multi-scale EBM, vector latent (model above) | 83.3 | 85.3 | 0.80 | 0.84 |
| two levels, detail = flow, 5,000 steps | 65.1 | 67.3 | 0.77 | 0.86 |
| **two levels, detail = EBM, 10,000 steps, w = 2** | **55.4** | not run | — | — |
| decoder limit (latents of real faces): vector → spatial | 80.4 → 37.7 | — | — | — |

Faces are sharper and most are well formed; some have defects. Sampling takes ≈ 0.1 s per image with flow detail and
0.2–0.3 s with EBM detail (0.004 s before). The flow detail had 5,000 steps and the EBM 10,000, so the gap
(65.1 → 55.4) is not only the effect of the EBM. Not yet the official best model: the test split was not run.
Grid: `artifacts/samples_cascade_flow_s0.png`.
How to continue: `PROJECT_STATE.md`, "Resume here".

## What worked and what did not
- **Worked:** longer training, a learned latent prior (EBM, then flow), guidance for label control, oversampling of glasses.
- **The new EBM closes the gap to the flow.** The old EBM failed because of its training (one noise level, short
  Langevin chains, no guidance), not because it is an energy. Same latents and same network size as the flow.
- **The decoder is now the limit.** Latents of real faces give FID 82.5 with this decoder; our prior gives 84.4.
  A better latent prior can gain only about 2 points.
- **Did not work:** adaptive routing (no gain over one decoder; a wide decoder of equal size is better), σ = 0.05,
  labels at every decoder layer, VGG16 perceptual loss (sharper images, but worse FID), a Heun sampler or more
  sampling steps for the detail EBM.

## Limits
- **Images are still blurry.** Laplacian energy is 0.003; real test faces have 0.028. One 64-D vector cannot store
  fine detail, and the pixel loss averages over what is missing.
- FID is far from the floor (85 vs 10.6) and is not comparable with published values.
- **Glasses change more than glasses.** When only glasses are switched, another predicted label changes in 30 % of
  cases (flow) or 26 % (multi-scale EBM). In the sample grid the glasses are almost always dark sunglasses, and the face can change too.
- Label metrics use our own classifier (balanced accuracy on real test faces: 0.93 / 0.97 / 0.80). Guidance can
  exaggerate what that classifier detects.
- The last step adds 2,000 steps. The gain (−3.6 FID) comes from more training at a lower rate, not from a new loss.
- The new EBM is close to a diffusion model whose score is the gradient of a scalar energy. It is not a classic EBM
  trained with MCMC negatives. The report must say this.
- Guidance and perceptual weight were chosen on val with seed 0 only. The test split was used for several models
  during the project, so small test differences need caution.
- The causal module uses a hypothesised graph. It supports no causal claim about real faces.
- The data are celebrity photos with subjective, biased labels ("Young"). Do not use the model on real people.

## How to reproduce (CPU, about 1 h per seed with evaluation; peak RAM < 5.5 GB)
Data and hashes: `docs/decisions/0003-data-source-and-dedupe.md`. Run the commands from the repo root:
```sh
P=.venv/bin/python; S=0
$P -m pytest -q
$P -m facevae.cli train-classifier --manifest data/celebahq64/manifest.csv --out artifacts/classifier --steps 1200
$P -m facevae.cli train --config configs/cvae_glasses_long.yaml --set train.seed=$S --set name=cvae_glasses_long_s$S
C=$(ls -d artifacts/runs/cvae_glasses_long_s$S-*)/checkpoint.pt
$P -m facevae.cli train-flow --config configs/flow.yaml --set cvae_checkpoint=$C --set seed=$S --set name=flow_glasses_long_s$S
$P -m facevae.cli train-ms-ebm --config configs/ms_ebm.yaml --set cvae_checkpoint=$C --set seed=$S --set name=ms_ebm_s$S
scripts/run_decft.sh $S test 2000 0     # fine-tune + evaluate -> artifacts/eval/test_decft_s${S}_n2000_p0.json
$P -m facevae.cli evaluate $(ls -d artifacts/runs/decft_s${S}_n2000_p0-*)/checkpoint.pt --split test \
  --classifier artifacts/classifier/classifier.pt --ms-ebm $(ls -d artifacts/runs/ms_ebm_s$S-*)/flow.pt \
  --flow-steps 100 --guidance 3 --out artifacts/eval/test_ms_ebm_s$S.json
$P scripts/compare_samples.py $(ls -d artifacts/runs/decft_s${S}_n2000_p0-*)/checkpoint.pt \
  $(ls -d artifacts/runs/flow_glasses_long_s$S-*)/flow.pt artifacts/samples_final_s$S.png
```
Keep one run directory per name: the scripts stop on duplicates.
