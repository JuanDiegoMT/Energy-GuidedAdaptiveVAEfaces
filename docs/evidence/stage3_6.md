# Evidence — Stages 3 to 6 on CelebA-HQ 64 (test split, frozen protocol)

Date 2026-12-17. CPU only (i5-1135G7, 8 threads, 7.5 GB RAM). One training seed (0) per model.
Protocol: `docs/evaluation_protocol.md` (frozen before test runs). Each generator: 3,000 steps, batch 64, β = 1
(except β-ladder rows). EBM Langevin steps chosen on **val** (0 / 100 / 300 → FID 302 / 242 / 200).

## Tests (TDD, RED → GREEN)
- `test_stage3_cvae.py` RED: 6 failed (no `cond_dim`) → GREEN. y reaches encoder and decoder, gradients to y,
  malformed y errors, seeded conditional sampling, fixed-z condition sweep, conditional training run.
- `test_stage4_ebm.py` RED: ImportError → GREEN. ULA on a Gaussian potential matches the exact ULA law
  N(m, s²/(1−h/(2s²))) (20,000 chains, tol ≈ 5 SE); zero steps; RNG reproducible; finite, detached output;
  frozen weights unchanged; U includes ½‖z‖²; contrastive loss sign; full train-ebm + ebm-sample pipeline.
- `test_stage5.py` RED: ImportError → GREEN. Gates sum to 1 (batch 1); expert/gate gradients; 1 expert = plain
  decoder; gate entropy; SCM do() recovers a known confounded intervention while naive conditioning does not;
  cycles rejected; MC dropout deterministic in eval, stochastic when on, no state change; ECE values; CLIs.
- `test_stage6_eval.py` RED: FID test failed (pytorch-fid calls `scipy.linalg.sqrtm(disp=…)`, removed in new
  SciPy) → own Fréchet formula → GREEN. Evaluate pipeline with mocked Inception; classifier learnability
  regression test (added after the BatchNorm bug below).
- Fast suite: **59 passed in 11 s** (`FACEVAE_THREADS=4`).

## Ablation table (test split, 2,000 samples, FID reference = 2,853 real test images)
| model | FID ↓ | recon MSE ↓ | −ELBO (β=1 terms) ↓ | attr bal. acc (S/E/Y) ↑ | joint acc ↑ | flip success (S/E/Y) ↑ | unintended (S/E/Y) ↓ | params (M) | ms/img |
|---|---|---|---|---|---|---|---|---|---|
| VAE β=1 | 348.0 | 0.00886 | -11310 | – | – | – | – | 2.17 | 0.39 |
| β-VAE β=2 | 319.2 | 0.00889 | -11290 | – | – | – | – | 2.17 | 0.56 |
| β-VAE β=4 | 269.3 | 0.00892 | -11234 | – | – | – | – | 2.17 | 0.59 |
| CVAE | 302.8 | 0.00890 | -11292 | 0.60 / 0.50 / 0.52 | 0.23 | 0.23 / 0.01 / 0.07 | 0.06 / 0.06 / 0.01 | 2.18 | 0.70 |
| CVAE + EBM (300 ULA steps) | **201.7** | 0.00890 | -11292 | **0.72** / 0.51 / **0.56** | **0.33** | **0.45** / 0.03 / **0.12** | 0.05 / 0.05 / 0.02 | 2.18 | 1.95 |
| CVAE + routing (4 experts) | 303.3 | 0.00934 | -11016 | 0.58 / 0.50 / 0.53 | 0.19 | 0.20 / 0.00 / 0.04 | 0.04 / 0.05 / 0.02 | 2.47 | 1.08 |
| CVAE wide (capacity control) | 296.4 | 0.00890 | -11295 | 0.61 / 0.51 / 0.55 | 0.26 | 0.19 / 0.02 / 0.07 | 0.08 / 0.05 / 0.01 | 2.45 | 1.66 |
| CVAE + dropout 0.1 | 326.2 | 0.00892 | -11277 | 0.62 / 0.50 / 0.53 | 0.27 | 0.27 / 0.01 / 0.08 | 0.08 / 0.09 / 0.03 | 2.18 | 1.25 |

(ms/img was measured while other jobs shared the CPU: treat it as rough. EBM params (0.09 M) not in the count.)

## Classifier reliability (real images, balanced accuracy S / E / Y)
val 0.93 / 0.98 / 0.79 · test 0.93 / 0.97 / 0.80. Smiling and Eyeglasses are reliable; Young is weaker,
so Young results are limited. The near-chance Eyeglasses score on generated images is therefore a generator
failure (glasses are rare, 5 %), not a classifier failure.

## Findings (one seed: small gaps may be noise)
- **EBM guidance helps most**: FID 303 → 202 and Smiling control 0.23 → 0.45 flip success, at ≈ 3× sampling
  cost. Energies stayed bounded (E_pos ≈ −4.3, E_neg ≈ +4.2 at step 1,500; reg 0.1), no non-finite values.
  Caveat: training negatives used 30-step chains; sampling used 300 steps (chosen on val). Chains started at
  N(0,I) barely move in 30 steps (‖z_neg‖ 7.9 vs ‖z_pos‖ 8.5): the EBM partly acts as a discriminator.
- β-VAE: higher β gives better FID (348 → 269) with almost the same MSE. Interpretation: less prior hole
  (aggregated posterior closer to N(0,I)). Not a disentanglement claim.
- CVAE control is weak: Eyeglasses ≈ chance, Young weak. 3,000 CPU steps are short; y may be ignored by a
  decoder that gets most information from z.
- Routing: **negative result**. No better than the plain CVAE or the capacity-matched control; worse ELBO
  and MSE. Gates collapsed toward one expert (usage ≈ 0.12/0.03/0.14/0.71, entropy 0.87 nats of max 1.39).
  No load-balancing penalty was used (balance_weight = 0); that ablation is not run.
- Dropout 0.1: slightly worse FID than the CVAE. MC dropout (z, y fixed, 10 passes): mean pixel std 0.018,
  vs 0.180 when z varies (generative diversity ≈ 10× larger). Classifier ECE on val (det. / MC):
  Smiling 0.019 / 0.019, Eyeglasses 0.005 / 0.006, Young 0.217 / 0.218 — MC dropout does not improve
  calibration; Young is poorly calibrated.
- Attribute SCM (graph = hypothesis Young → Eyeglasses, Young → Smiling): val log-lik −1.359 vs −1.381
  (independent). P(Young=1 | Eyeglasses=1) = 0.34 but P(Young=1 | do(Eyeglasses=1)) = 0.78 under the
  assumed graph. Assumption-dependent demonstration, not a causal finding. Not part of the FID ladder.

## Bugs found and fixed (evidence-led)
1. RAM exhaustion (swap 3.3 GB, 2 s/step) when the classifier ran beside training: classifier stored float
   images (1.2 GB). Fix: uint8 storage.
2. Classifier stuck at balanced accuracy 0.50 (constant output). Reproduced on a 4,000-image subset; adding
   BatchNorm fixed it (0.90 val in 1,200 steps). Regression test added.
3. Machine OOM (GNOME warning, session lost): MC-dropout classifier pass ran without `torch.no_grad()`, so
   autograd kept every activation. Fix: `no_grad`; peak RSS now 0.8 GB.
4. Thread oversubscription made the EBM 20× slower: `FACEVAE_THREADS` now limits torch threads.

## Artifacts (local, not in Git)
`artifacts/eval/*.json`, `artifacts/ablation_table.md`, `artifacts/uncertainty.json`, `artifacts/scm_demo.json`,
`artifacts/runs/*/{samples,reconstructions,traversal}.png`, `artifacts/runs/ebm-*/guided_*.png`.

## Seed replication: CVAE vs CVAE + EBM (3 training seeds, test split)
Seeds 0, 1, 2 (`train.seed` for the CVAE, `seed` for its EBM). Same configs and budgets; EBM 300 ULA steps.
Sampling z / Langevin noise seed fixed at 0 for all. Script: `scripts/run_seeds.sh`. Summary: `artifacts/eval/seeds_summary.json`.

| metric | CVAE (mean ± sd) | CVAE + EBM (mean ± sd) |
|---|---|---|
| FID ↓ | 326.7 ± 20.7 (303, 340, 337) | **215.0 ± 11.9** (202, 219, 225) |
| Smiling flip success ↑ | 0.225 ± 0.039 | **0.435 ± 0.016** |
| Smiling balanced acc ↑ | 0.607 ± 0.017 | **0.732 ± 0.013** |
| joint accuracy ↑ | 0.238 ± 0.013 | **0.337 ± 0.004** |
| Young flip success ↑ | 0.062 ± 0.009 | 0.119 ± 0.013 |

Paired FID change per seed: −101, −121, −112 (mean −112 ± 10). The EBM gain is consistent across all three
seeds and much larger than the seed-to-seed spread, so it is not training-seed noise (n = 3; same z sample).
The CVAE seed spread (sd ≈ 21 FID) also shows that single-seed gaps below ~40 FID in the ladder above
(e.g. CVAE 303 vs wide 296 vs routing 303) cannot be separated from noise.
