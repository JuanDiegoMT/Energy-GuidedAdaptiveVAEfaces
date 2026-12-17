# Evidence — Stage 1 (real baseline) and Stage 2 (β ladder) on CelebA-HQ 64

Date 2026-12-17. Fedora PC, i5-1135G7 (8 threads), CPU only, torch 2.16.0+cpu, Python 3.13.
Data: manifest sha256 `ec6d4406…`, train 24,184 / val 2,955. One training seed (0) per model.

## Tests (TDD)
- `tests/test_stage2_beta.py`: RED (ImportError `facevae.evaluation.traversal`) → GREEN.
  First GREEN attempt failed on float32 cancellation in the β test; fixed by testing in float64 (test bug, not code bug).
- Covers: β scales only the KL term; RAM image cache equals disk reads; traversal changes one dim only;
  top-KL ranking; `traverse` CLI journey.

## Runs (configs/beta{1,2,4}.yaml, 3,000 steps, batch 64, ≈ 8 epochs, ≈ 10–12 min each)
| β | run | val recon NLL | val KL | ELBO (β=1 terms) | posterior-mean MSE/pixel | active units |
|---|---|---|---|---|---|---|
| 1 | beta1_vae-20261217T151335Z-37bcfb | −11,654 | 214.9 | −11,439 | 0.00866 | 64/64 |
| 2 | beta2_vae-20261217T152955Z-3ccc3a | −11,609 | 187.0 | −11,422 | 0.00868 | 64/64 |
| 4 | beta4_vae-20261217T154919Z-27a0c1 | −11,520 | 159.7 | −11,360 | 0.00871 | 64/64 |

(NLL in nats/image with σ = 0.1; negative because the Gaussian density is > 1 at small σ.)

## Observations
- Higher β lowers KL (215 → 160 nats) and slightly raises reconstruction NLL; pixel MSE almost unchanged.
  Reason: with σ = 0.1 the reconstruction weight is 1/(2σ²) = 50 per squared error, so β ≤ 4 is a weak
  change relative to the 12,288-pixel term. A larger β range or larger σ would show a stronger trade-off.
- No posterior collapse: all 64 units active (threshold 0.01), every dim KL > 1 nat.
- Reconstructions are blurry; prior samples are worse than reconstructions (mixed faces, blobs):
  the aggregated posterior does not fill N(0, I). This motivates the Stage 4 latent EBM.
- Traversals (top-8 KL dims) change lighting, background and hair darkness together: entangled.
  β ≤ 4 does not give visible disentanglement here; no claim of disentanglement is made.
- Grids: `artifacts/runs/<run>/{samples,reconstructions,traversal}.png` (local, not in Git).
