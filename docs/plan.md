# Plan, requirements matrix, budgets and risks

States: **I** implemented · **S** smoke-tested · **T** trained on real data · **E** evaluated · **X** experimentally supported.

## Requirements → milestone → validation

| Req | Milestone | Validation | State |
|---|---|---|---|
| R1 manifest with ids, identity, ordered attrs, split | S0 | test_manifest, validate-manifest CLI | I, S (synthetic) |
| R2 −1/+1→0/1, missing ≠ negative | S0 | test_pm1_conversion | I, S |
| R3 verified HQ→CelebA join, one-to-one | S0 | test_parse_celeba_files_and_join, duplicate test | I (format fixtures only) |
| R4 identity-disjoint reproducible split | S0 | test_identity_disjoint_split | I, S |
| R5 batch contract [B,3,64,64] [0,1], [B,K], ids | S0 | test_synthetic_dataset_and_batch_contract | I, S |
| R6 checkpoint save/load/exact resume | S0 | test_resume_matches_uninterrupted_run | I, S (CPU) |
| R7 bounded CLI journey | S0 | test_cli_journey | I, S |
| R8 VAE shapes, reparam, grads | S1 | test_vae | I, S |
| R9 explicit loss reductions, KL vs reference | S1 | test_losses | I, S |
| R10 tiny-subset recon decreases | S1 | test_tiny_subset_reconstruction_improves | I, S (synthetic) |
| R11 real-data counts and joins | S0 | prepare-celebahq + validate | I, S, T (real data) |
| R12 baseline VAE on CelebA-HQ 64 | S1 | pilot run, val loss, active units, grids | I, S, T, E |
| R13–R20 β-VAE, CVAE, EBM, Langevin, routing, causal, uncertainty, evaluation | S2–S6 | tests/test_stage{2..6}_*.py, docs/evidence/stage3_6.md | I, S, T, E (1 seed) |

## Stages (each starts only after the previous acceptance holds)
0. Data and software foundation — done on synthetic data; real-data audit blocked.
1. Baseline VAE — code done and smoke-tested; real pilot blocked.
2. β-VAE (β ∈ {1, 2, 4}, same budget) + traversals.
3. CVAE: concatenate y to encoder input (as channels) and decoder input (with z); fixed-z sweeps.
4. Frozen CVAE + latent EBM, Langevin (unadjusted, T = 1), Gaussian-potential sampler test first.
5A routing · 5B attribute dependencies (synthetic SCM test first) · 5C MC dropout.
6. Frozen protocol, FID (verified implementation), independent attribute classifier, ablation ladder.

## Compute budgets (proposed; measured numbers marked)
- Hardware: Intel i7-1165G7 (4 cores/8 threads), 15.8 GB RAM, Intel Iris Xe (no CUDA). **CPU only.**
- Measured: baseline VAE (2.17 M params) at batch 64 ≈ 0.25 s/step on CPU (synthetic data, 20 steps).
- Smoke: ≤ 5 min CPU per stage (fast suite ≈ 20 s).
- Pilot (proposed): 2,000 steps ≈ 9 min CPU for baseline. 5 epochs of 24k images ≈ 1,900 steps.
- Full (needs your decision): e.g. 30 epochs ≈ 11k steps ≈ 50 min per model per seed on CPU;
  3 seeds × 7 ladder models ≈ 18 h CPU, before FID. A rented/Colab GPU would cut this a lot.

## Risks
- **Disk: 3.8 GB free on C:.** Original CelebA (≈10 GB+) or CelebAMask-HQ zip (≈3 GB + extraction) does not fit safely.
- Mapping file source not verified yet (see research_notes).
- CPU only: EBM sampling and FID will be slow; seeds may be reduced (will be reported).
- Dataset terms: non-commercial research only; the person must accept them.
- Synthetic fixture passes are not evidence about faces.
