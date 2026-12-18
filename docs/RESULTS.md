# Final results (2026-12-18)

## Best model
A conditional VAE (64-D latent; labels Smiling, Eyeglasses, Young) with three training stages:
1. CVAE, 6,000 steps, rows with eyeglasses repeated 5× (`configs/cvae_glasses_long.yaml`).
2. Latent flow-matching prior on the frozen latent space, with classifier-free guidance and EMA (`configs/flow.yaml`).
3. Decoder-only fine-tune, 2,000 more steps, pixel loss, lower learning rate (2e-4). The encoder is frozen, so the flow stays valid.

Sampling: noise → 100 Euler steps with guidance w = 3 → decoder. About 0.003 s per image on CPU.

## Main table (test split, FID with 2,000 samples, mean ± sd over 3 training seeds)
| model | FID ↓ | joint label accuracy ↑ | Smiling flip ↑ | glasses flip ↑ | Young flip ↑ |
|---|---|---|---|---|---|
| CVAE, 3,000 steps | 326.7 ± 20.7 | 0.24 | 0.22 | 0.02 | — |
| CVAE, oversampled, 6,000 steps | 233.9 ± 2.3 | 0.29 | 0.45 | 0.17 | 0.11 |
| + latent EBM (300 Langevin steps) | 146.6 ± 1.4 | 0.41 | 0.66 | 0.12 | 0.16 |
| + latent flow prior, w = 3 (instead of the EBM) | 88.5 ± 0.1 | 0.79 | 0.97 | 0.85 | 0.71 |
| **+ decoder fine-tune, pixel loss** | **84.9 ± 0.9** (85.6, 83.9, 85.1) | **0.83 ± 0.01** | 0.97 | 0.84 ± 0.04 | 0.75 |
| real val faces vs test (floor) | 10.6 | — | — | — | — |

Full ablations: `docs/evidence/stage3_6.md`. Published models: `docs/sota_comparison.md`.

## What worked and what did not
- **Worked:** longer training, a learned latent prior (EBM, then flow), guidance for label control, oversampling of glasses.
- **The flow replaces the EBM.** The final model is therefore not energy-guided. The EBM is a real gain over N(0, I)
  (−87 FID), but the flow prior on the same latents is 58 FID better.
- **Did not work:** adaptive routing (no gain over one decoder; a wide decoder of equal size is better), σ = 0.05,
  labels at every decoder layer, VGG16 perceptual loss (sharper images, but worse FID).

## Limits
- **Images are still blurry.** Laplacian energy is 0.003; real test faces have 0.028. One 64-D vector cannot store
  fine detail, and the pixel loss averages over what is missing.
- FID is far from the floor (85 vs 10.6) and is not comparable with published values.
- **Glasses change more than glasses.** When only glasses are switched, another predicted label changes in 30 % of
  cases. In the sample grid the glasses are almost always dark sunglasses, and the face can change too.
- Label metrics use our own classifier (balanced accuracy on real test faces: 0.93 / 0.97 / 0.80). Guidance can
  exaggerate what that classifier detects.
- The last step adds 2,000 steps. The gain (−3.6 FID) comes from more training at a lower rate, not from a new loss.
- Guidance and perceptual weight were chosen on val with seed 0 only. The test split was used for several models
  during the project, so small test differences need caution.
- The causal module uses a hypothesised graph. It supports no causal claim about real faces.
- The data are celebrity photos with subjective, biased labels ("Young"). Do not use the model on real people.

## How to reproduce (CPU, about 45 min per seed with evaluation; peak RAM < 5.5 GB)
Data and hashes: `docs/decisions/0003-data-source-and-dedupe.md`. Run the commands from the repo root:
```sh
P=.venv/bin/python; S=0
$P -m pytest -q
$P -m facevae.cli train-classifier --manifest data/celebahq64/manifest.csv --out artifacts/classifier --steps 1200
$P -m facevae.cli train --config configs/cvae_glasses_long.yaml --set train.seed=$S --set name=cvae_glasses_long_s$S
C=$(ls -d artifacts/runs/cvae_glasses_long_s$S-*)/checkpoint.pt
$P -m facevae.cli train-flow --config configs/flow.yaml --set cvae_checkpoint=$C --set seed=$S --set name=flow_glasses_long_s$S
scripts/run_decft.sh $S test 2000 0     # fine-tune + evaluate -> artifacts/eval/test_decft_s${S}_n2000_p0.json
$P scripts/compare_samples.py $(ls -d artifacts/runs/decft_s${S}_n2000_p0-*)/checkpoint.pt \
  $(ls -d artifacts/runs/flow_glasses_long_s$S-*)/flow.pt artifacts/samples_final_s$S.png
```
Keep one run directory per name: the scripts stop on duplicates.
