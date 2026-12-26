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

## Follow-ups (2026-12-17/18): balanced routing, capacity control seeds, Eyeglasses control
Tests: `tests/test_stage7_followups.py` — RED (ImportError `balance_penalty`) → GREEN for the penalty and
`cond_every_layer` tests. The two oversampling tests were written together with the code (no separate RED run).
Suite: 67 passed. Scripts: `scripts/run_followups.sh`, `scripts/diag_condition_use.py`.
Summary JSON: `artifacts/eval/routing_seeds_summary.json`.

### Routing with load-balance penalty (`configs/cvae_routed_bal.yaml`, weight 1000)
Penalty = E · Σ_e (batch-mean gate_e)², 1 when usage is uniform, E when one expert takes all.
Pilot (400 steps): weight 100 → usage 0.34/0.11/0.09/0.47; weight 1000 → 0.32/0.28/0.18/0.22. Chose 1000.

| model (test) | seeds | FID ↓ (mean ± sd) | recon MSE | Smiling flip | joint acc |
|---|---|---|---|---|---|
| CVAE | 3 | 326.7 ± 20.7 | 0.0089 | 0.22 ± 0.04 | 0.24 ± 0.01 |
| routing, no balance | 1 | 303.3 | 0.0093 | 0.20 | 0.19 |
| routing + balance | 3 | 331.4 ± 19.0 (336, 311, 348) | 0.0092 | 0.18 ± 0.04 | 0.28 ± 0.00 |
| wide control (same params, no routing) | 3 | **294.1 ± 5.5** (296, 288, 298) | 0.0089 | 0.23 ± 0.05 | 0.25 ± 0.01 |

- The penalty works mechanically: final usage 0.24/0.25/0.27/0.24. But per-sample gate entropy is 1.36 of
  max 1.39 nats: every image uses all experts almost equally. The experts are averaged, not specialised.
- Balanced routing is not better than the plain CVAE and is worse than the capacity-matched control
  (FID +37 on average, worse MSE). **Routing remains a negative result** in this setting.
- The capacity-matched wide decoder is the best non-EBM decoder (FID 294 ± 6 vs CVAE 327 ± 21).

### Eyeglasses control (1 seed each, seed 0)
Diagnostic (`scripts/diag_condition_use.py`, 196 real test faces with glasses, decode(μ(x,y), y)):
| model | glasses seen in reconstruction (y=1) | same z, y=0 | flip success (prior z) | Eyeglasses bal. acc |
|---|---|---|---|---|
| CVAE | 11 % | 7 % | 0.01 | 0.50 |
| y at every decoder layer (`cvae_ydeep`) | 11 % | 6 % | 0.01 | 0.50 |
| glasses rows oversampled 5× (`cvae_glasses`) | **29 %** | 9 % | **0.06** | 0.53 |

- Root cause: the decoder cannot draw glasses even when it reconstructs a real face with glasses (11 %).
  Thin dark frames are lost in the blurry Gaussian-decoder output. It is not mainly a conditioning problem:
  feeding y to every layer changed nothing. (Smiling, by contrast, is used: 92 % with y=1 vs 25 % with y=0.)
- Oversampling helps a little (reconstruction 11 → 29 %, flip 0.01 → 0.06) at the same FID (303) and MSE.
  Eyeglasses control is still poor. Next levers: longer training, a sharper decoder/likelihood (smaller σ or
  perceptual loss), and the EBM on top of the oversampled CVAE.

## Next step (2026-12-18): Eyeglasses levers and EBM on better decoders
Script: `scripts/run_next.sh` (+ one queued EBM run). Test split, frozen protocol. No new code (configs only).
Perceptual loss was not tried: it needs a pretrained network download; σ was the CPU-cheap sharpness lever.

### Eyeglasses levers (all with glasses rows oversampled 5×, seed 0)
| model | steps | σ | FID ↓ | glasses in recon (y=1) | glasses flip ↑ | Smiling flip ↑ | Eyeglasses bal. acc |
|---|---|---|---|---|---|---|---|
| `cvae_glasses` | 3,000 | 0.1 | 302.9 | 29 % | 0.06 | 0.23 | 0.53 |
| `cvae_glasses_long` (A) | **6,000** | 0.1 | **232.0** | **39 %** | **0.15** | **0.42** | **0.57** |
| `cvae_glasses_sharp` (B) | 3,000 | **0.05** | 332.9 | 28 % | 0.04 | 0.08 | 0.51 |

- Lever A (2× training) helps everything: FID −71, glasses control 0.06 → 0.15, Smiling 0.23 → 0.42.
  Caveat: 2× compute, so it is not a matched-budget comparison with the 3,000-step ladder. The 3,000-step
  models were under-trained.
- Lever B (σ 0.05) is worse: KL rises (≈ 259 vs ≈ 214 nats), z keeps more information, the decoder uses y
  less, and prior samples get worse. Sharper likelihood alone does not help here.

### EBM on better decoders (300 ULA steps, same EBM config)
| decoder | seeds | FID without EBM | FID with EBM | Smiling flip (no EBM → EBM) | glasses flip (no EBM → EBM) | joint acc (no EBM → EBM) |
|---|---|---|---|---|---|---|
| CVAE (3,000) | 3 | 326.7 ± 20.7 | 215.0 ± 11.9 | 0.22 → 0.44 | 0.02 → 0.03 | 0.24 → 0.34 |
| wide control (3,000) | 3 | 294.1 ± 5.5 | **190.7 ± 4.4** (186, 191, 195) | 0.23 → 0.48 | 0.02 → 0.01 | 0.25 → 0.34 |
| `cvae_glasses_long` (6,000) | 1 | 232.0 | **145.4** | 0.42 → **0.68** | 0.15 → 0.11 | — → 0.41 |

- The EBM gain repeats on every decoder (−104 to −112 FID on 3 seeds; −87 on the long model).
- Best overall: oversampled, 6,000-step CVAE + EBM: FID 145, Smiling control 0.68, joint acc 0.41
  (1 seed; seed sd ≈ 5–21 FID).
- The EBM does not improve glasses control (0.15 → 0.11, 1 seed: may be noise). The aggregated-posterior
  correction targets typical faces, and glasses stay rare.

## Best model: 3 seeds, and wide decoder with the same recipe (2026-12-18)
Script: `scripts/run_best.sh`. Recipe: CVAE, glasses rows oversampled 5×, 6,000 steps. Test split, frozen protocol.
Summary file: `artifacts/eval/glasses_long_seeds_summary.json`.

| model | seeds | FID ↓ | Smiling flip ↑ | glasses flip ↑ | Young flip ↑ | joint acc ↑ | glasses bal. acc | glasses in recon (y=1) |
|---|---|---|---|---|---|---|---|---|
| `cvae_glasses_long` | 3 | 233.9 ± 2.3 (232.0, 236.5, 233.3) | 0.45 ± 0.02 | 0.17 ± 0.02 | 0.11 ± 0.02 | 0.29 ± 0.02 | 0.58 ± 0.02 | 42 % (39, 45, 43) |
| `cvae_glasses_long` + EBM | 3 | **146.6 ± 1.4** (145.4, 146.2, 148.1) | **0.66 ± 0.05** | 0.12 ± 0.01 | 0.16 ± 0.01 | **0.41 ± 0.01** | 0.56 ± 0.01 | — |
| `cvae_best` (wide ×1.15) | 1 | 229.8 | 0.39 | 0.19 | 0.12 | 0.33 | 0.60 | 45 % |
| `cvae_best` + EBM | 1 | **142.6** | 0.60 | 0.12 | 0.19 | **0.43** | 0.59 | — |

- The FID 145 result holds: 3 seeds give 146.6 ± 1.4. The paired EBM gain is −87 ± 2 FID on every seed.
- Seed spread is much smaller at 6,000 steps (sd 2.3) than at 3,000 steps (sd 21).
- The EBM again lowers glasses control (0.17 → 0.12 on all 3 seeds). This is now a consistent effect, not noise.
- The wide decoder with the same recipe is about 4 FID better (1 seed). This gap is inside 2 sd, so it is not proven.

## SOTA-inspired latent prior: flow matching + classifier-free guidance + EMA (2026-12-18)
Why: LSGM and latent diffusion (LDM) put a learned diffusion/score prior in the autoencoder latent instead of
N(0, I). Our latent is 64-D, so this is cheap on CPU. See `docs/sota_comparison.md`.
Code: `src/facevae/models/flow.py`, `src/facevae/training/flow.py`, `configs/flow.yaml`, CLI `train-flow`,
`evaluate --flow --flow-steps --guidance`. Tests: `tests/test_stage8_flow.py`.
Method: rectified flow, MLP velocity net (4 layers, 512 wide, ≈ 0.6 M params), 20,000 steps, batch 512,
AdamW 1e-3 cosine, EMA 0.999, y dropped with p = 0.1. Trained on the **same** posterior cache as each seed's EBM
(`latent_cache.pt`), on the same frozen `cvae_glasses_long` decoder. Sampling: Euler ODE, 100 steps, from the
same N(0, I) noise as the other rows. Training time ≈ 6–8 min per seed on CPU.
Guidance w was picked on **val** (seed 0): FID 87.7 / 86.3 / 86.2 for w = 1 / 2 / 3; joint acc 0.64 / 0.72 / 0.78.
EBM on val (same decoder): FID 144.5, joint 0.43. Then test once, 3 seeds, w = 1 (ablation) and w = 3 (picked).
Summary file: `artifacts/eval/flow_vs_ebm_summary.json`. Script: `scripts/run_flow.sh`.

| prior on `cvae_glasses_long` (3 seeds, test) | FID ↓ | joint acc ↑ | Smiling flip | glasses flip | Young flip | glasses unintended ↓ | s / image |
|---|---|---|---|---|---|---|---|
| N(0, I) | 233.9 ± 2.3 | 0.29 ± 0.02 | 0.45 | 0.17 | 0.11 | 0.09 | 0.001 |
| latent EBM, 300 ULA steps | 146.6 ± 1.4 | 0.41 ± 0.01 | 0.66 | 0.12 | 0.16 | 0.06 | 0.002 |
| **flow prior, w = 1** | **89.9 ± 0.9** | 0.64 ± 0.03 | 0.92 | 0.49 | 0.45 | 0.15 | 0.002 |
| **flow prior + CFG, w = 3** | **88.5 ± 0.1** (88.5, 88.6, 88.5) | **0.79 ± 0.03** | **0.97** | **0.85** | **0.71** | 0.29 | 0.003 |

- The flow prior beats the EBM by −57 FID on every seed, at the same decoder and similar sampling cost.
  Reason: the EBM is a small correction to N(0, I) trained with short-run chains; the flow learns the whole
  aggregated posterior with a plain regression loss (no MCMC in training).
- The eyeglasses problem is solved at the prior level: flip 0.12 → 0.85, balanced acc 0.56 → 0.93.
  So the decoder **can** draw glasses; N(0, I) and the EBM put z in regions where it does not.
- Cost of guidance: when glasses are switched, other attributes change more (unintended 0.06 → 0.29).
  w = 3 trades independence for control. w = 1 keeps unintended at 0.15.
- Memorization check (`scripts/flow_memorization.py`, seed 0): median nearest-train-latent distance of flow
  samples 5.88 (w = 1) / 6.07 (w = 3) vs 5.95 for real test faces; only 0.2 % of samples are closer than the
  1 % quantile of test faces. The flow does not copy training latents.
- Caveat: attribute numbers come from our own classifier. CFG can push images toward what that classifier
  likes. Visual checks are still needed.

## Decoder fine-tune and VGG16 perceptual loss (2026-12-18)
Tests first: `tests/test_stage9_perceptual.py` RED (missing modules; later missing `joint_shift`) → GREEN; suite 79 passed.
Code: `src/facevae/perceptual.py`, `src/facevae/training/decoder_finetune.py`, CLI `finetune-decoder`, `scripts/run_decft.sh`.
Download: torchvision VGG16 (528 MB, sha256 `397923af…`), approved by the owner.
Method: encoder frozen; decoder trained with pixel NLL + p × distance on relu1_2, relu2_2, relu3_3. p = 0 is the
control with the same steps. Deviation from the request: decoder fine-tune instead of a full retrain, because VGG adds
≈ 1–2.4 s per step, and a frozen encoder isolates the effect of the loss.

Val, seed 0, flow prior w = 3 (before fine-tune: FID 86.2). HF = Laplacian energy; real val faces 0.0277.
| steps | p | FID ↓ | HF | recon MSE | joint acc |
|---|---|---|---|---|---|
| 600 | 0 | 84.5 | 0.0028 | 0.00824 | 0.81 |
| 600 | 3,000 | 85.4 | 0.0035 | 0.00826 | 0.83 |
| 600 | 10,000 | 89.4 | 0.0044 | 0.00832 | 0.82 |
| 600 | 30,000 | 91.4 | 0.0051 | 0.00845 | 0.84 |
| 2,000 | **0 (selected)** | **83.9** | 0.0029 | 0.00825 | 0.83 |
| 2,000 | 10,000 + random shift, 32 images/step | 89.1 | 0.0046 | 0.00831 | 0.86 |

Test: p = 0, 3 seeds: **84.9 ± 0.9**, better than 88.5 on every seed. p = 10,000, seed 0: 91.1 (control 85.6), joint acc 0.86.
- Negative result for FID: more perceptual weight gives sharper edges and worse FID. The grids show a fine grid
  texture. Likely cause: the decoder invents texture from its stride-2 layers. The random shift did not remove it.
- Not tested: a full retrain with this loss, resize-convolution decoder, adversarial loss, larger spatial latent.
Summary: `artifacts/eval/decft_summary.json`.

## Multi-scale latent EBM (2026-12-18)
Goal: close the gap between the latent EBM and the flow prior and keep an energy.
Tests first: `tests/test_stage10_multiscale_ebm.py` RED (5 failed, missing modules) → GREEN; suite 84 passed.
Code: `src/facevae/models/multiscale_energy.py` (read its header first), `training/multiscale_ebm.py`, `configs/ms_ebm.yaml`,
CLI `train-ms-ebm`, `evaluate --ms-ebm --guidance --mcmc --mcmc-scale`, `scripts/run_ms_ebm.sh`.

| | old EBM | multi-scale EBM |
|---|---|---|
| energy | ½‖z‖² + E(z, y) | ½‖z‖² + (a/s)·e(z, θ, y), noise level θ |
| training | positives vs 30-step Langevin negatives | denoising score matching: ‖∇e − v‖², no chains |
| sampling | 300 Langevin steps at one level | 100 deterministic steps from noise to data; optional MALA |
| guidance | no | yes; the guided energy is still a scalar energy |

This is an energy-parametrised diffusion model in the latent space. The idea is known in the literature; only the
combination with this CVAE is ours. Same latents, network size, steps and optimizer as the flow (≈ 11 min vs 6–8 min).

Val, seed 0, fine-tuned decoder (flow: 83.9; latents of real val faces: 80.4):
| w | MALA steps per level | step scale | acceptance | FID ↓ | joint acc |
|---|---|---|---|---|---|
| 1 | 0 | — | — | 84.8 | 0.69 |
| 1 | 5 | 0.6 | 0.77 | 81.3 | 0.71 |
| **3 (selected)** | **0** | — | — | **83.3** | 0.82 |
| 3 | 2 | 0.2 | 0.95 | 82.5 | 0.82 |
| 3 | 2 | 1.0 | 0.50 | 90.5 | 0.81 |
| 3 | 5 | 0.6 | 0.73 | 119.5 | 0.71 |

Selection: w = 3 without MALA. The small MALA setting was 0.8 FID better, but that is inside seed noise, it costs 3.5×
more time and it changes other labels more. It was tested as a declared second option.

Test, 3 seeds, same decoder per seed:
| prior | FID ↓ | joint acc ↑ | glasses flip ↑ | glasses unintended ↓ | s / image |
|---|---|---|---|---|---|
| old EBM | 144.5 ± 4.0 (146.2, 140.0, 147.3) | 0.44 ± 0.01 | 0.14 | 0.08 | 0.002 |
| **multi-scale EBM, w = 3** | **84.4 ± 0.8** (85.3, 84.1, 83.7) | 0.81 ± 0.01 | 0.84 | 0.26 ± 0.05 | 0.004 |
| + 2 MALA steps, scale 0.2 | 84.4 ± 1.6 | 0.82 ± 0.01 | 0.80 | 0.34 ± 0.04 | 0.014 |
| flow, w = 3 | 84.9 ± 0.9 (85.6, 83.9, 85.1) | 0.83 ± 0.01 | 0.84 | 0.30 ± 0.05 | 0.003 |
| latents of real test faces | 82.5 ± 1.6 (83.8, 80.8, 82.9) | — | — | — | — |

- −60 FID against the old EBM on average, and better on every seed. Tie with the flow: the sign of the difference changes between seeds.
- MALA helps without guidance (84.8 → 81.3) and hurts with w = 3 when it mixes more. A possible reason: the guided
  energies of the different noise levels do not belong to one common clean distribution, so a chain that reaches
  equilibrium leaves the data region. This is a hypothesis; one seed only.
- Memorization (seed 0): median nearest-train distance 6.18 vs 5.95 for real test faces. No copying found.
- The reference "latents of real test faces" uses the same images as the FID reference, so it is a little optimistic.
Summary: `artifacts/eval/ms_ebm_summary.json`, `artifacts/eval/decoder_ceiling_test.jsonl`.

## Spatial latent and two-level model (2026-12-18, IN PROGRESS, seed 0 only)
Code: `models/spatial.py`, `models/multiscale_energy.py` (`WithContext`), `evaluation/protocol.py` (`cascade_prior`),
`training/flow.py` (attention, noise shift, base checkpoint, resume). Configs: `cvae_spatial`, `ms_ebm_spatial`, `cascade`.
Tests first: `test_stage11_spatial.py`, `test_stage12_cascade.py`, `test_stage13_resume.py`; suite 97 passed. The first
version of `test_latent_is_spatial` was too strict (GroupNorm statistics are global); the threshold was relaxed.

Decoder limit = FID with latents of real val faces. Vector model: 80.4.
| latent | σ | steps | s / step | KL (nats) | recon MSE | decoder limit ↓ |
|---|---|---|---|---|---|---|
| 8×8×8 | 0.1 | 1,000 | 0.91 | 464 | 0.0077 | 135.7 |
| 8×8×8 | 0.05 | 1,000 | 0.90 | 976 | 0.0063 | 109.7 |
| 16×16×4 | 0.1 | 1,000 | 1.20 | 899 | 0.0061 | 91.4 |
| **16×16×4** | 0.1 | **6,000** | 1.25 | 969 | **0.0021** | **37.7** |

Priors on the 16×16×4 latent (val; vector multi-scale EBM = 83.3):
| prior | steps | w | FID ↓ | joint acc | visual check (10 samples) |
|---|---|---|---|---|---|
| flow, conv net | 10,000 | 1 / 2 / 3 | 70.8 / 69.1 / 68.6 | 0.63 / 0.84 / 0.92 | sharp, many deformed faces |
| flow, + attention, noise shift 3 | 10,000 | 1 | 68.4 | 0.66 | same problem |
| **two levels, flow detail** | 5,000 | 1 | **65.1** | 0.80 | most faces well formed; some defects |

- FID alone was misleading: the one-level samples had a better FID than the vector model and worse faces.
- Two levels: the vector multi-scale EBM (w = 3) draws a coarse face; the second prior adds detail given that image.
- The detail level as an EBM was stopped at step ≈ 1,500 of 10,000 (the PC was needed). It has no result. That run
  had no saved state. Training now saves `resume.pt` every 100 steps and continues exactly.
- The decoder fine-tune was not applied to the spatial CVAE.
- Test, seed 0, two levels with flow detail (w = 1, the only value tried): FID 67.3, joint acc 0.77, glasses flip 0.86 (vector EBM, seed 0: 85.3).

### Detail EBM, seed 0, and a memory fix (2026-12-20)
- Detail level as an EBM, 10,000 steps (≈ 4 h), seed 0, val, w = 1: **FID 55.4** (flow detail, 5,000 steps: 65.1).
  Different prior and different step count, so this is not a clean EBM-vs-flow comparison.
- The evaluation with w = 2 was killed by the kernel OOM killer (4 GB RAM + 2 GB swap). Cause: guidance runs the
  net twice with gradients, in batches of 500. Fix: `protocol.BATCH = 100` for sampling and decoding.
  Test first: batch-size check (RED: no `BATCH`, then GREEN), later merged into `test_cascade_pipeline`; suite 97 passed.
  Every sample is independent of its batch, so results do not change (w = 1 re-run: same FID). Peak after the fix:
  1.6 GB RAM + 0.6 GB swap (other apps were open).
- Seed 0, val, EBM detail: w = 1 → FID 55.40, joint acc 0.83, flips Smiling / glasses / Young 0.91 / 0.90 / 0.76;
  w = 2 → FID 55.35, joint acc 0.85, flips 0.93 / 0.92 / 0.79, glasses unintended change 0.29 → 0.26. 0.33 s per image.
- New `scripts/run_cascade_seeds.sh "<seeds>" <split> <steps> <kind:w ...>`: spatial CVAE + detail level + evaluation
  for several seeds, one job at a time, resumable.
- 3 seeds, val, EBM detail (2026-12-21): w = 1 → FID 54.5 ± 0.8 (55.40, 54.14, 53.98), joint acc 0.83;
  w = 2 → 54.4 ± 0.8 (55.35, 54.15, 53.73), joint acc 0.85. Seeds 1 and 2 ran with `scripts/run_cascade_seeds.sh`
  (seed 1 stopped at step 3,000 by a time limit and resumed exactly). Peak RAM 2.4 GB. Test split not run.

### Sampler of the detail EBM: Euler vs Heun (2026-12-21, negative result)
Idea from EDM (Karras et al., 2022): a 2nd-order Heun solver needs fewer steps. New `--solver heun` (test first:
`test_heun_is_more_accurate_than_euler_with_few_steps`; a first version that averaged the gradients inside the
rotation step stayed 1st order and failed; the trapezoid rule is 2nd order, error ÷4 per doubling). Seed 0, val, w = 2,
same noise for every row:
| solver, steps | net calls | FID ↓ | joint acc | s / image |
|---|---|---|---|---|
| **Euler (rotation), 50 (current)** | 50 | **55.35** | 0.85 | 0.33 |
| Euler, 100 | 100 | 56.11 | 0.84 | 0.57 |
| Heun, 25 | 50 | 57.03 | 0.84 | 0.31 |
| Heun, 50 | 100 | 56.97 | 0.84 | 0.59 |
- A more exact solution of the ODE gives a slightly worse FID (+0.8 to +1.7). The sampler error is not the limit; the
  learned energy is. Euler with 50 steps stays. Seeds 1 and 2 were not run (no gain on seed 0).

### Adversarial + perceptual decoder fine-tune of the spatial CVAE (2026-12-22)
Idea from VQGAN (Esser et al., 2021): PatchGAN discriminator, hinge loss, adaptive weight
λ = ‖∇rec‖ / ‖∇adv‖ at the last decoder layer; plus the VGG16 perceptual loss. Encoder frozen, so the detail EBM and
the level-1 model stay valid. New `src/facevae/adversarial.py`, flags `--adv-weight`, `--adv-start`.
- RED: `tests/test_stage14_adversarial.py` → 4 failed (module missing). A wrong test value for the hinge loss
  (VQGAN uses 0.5 × sum) gave 1 failed, 3 passed; the test was fixed. GREEN: 102 passed.
- Pilot: 40 steps, p = 3000, adv = 0.5: stable, d_loss ≈ 1.0, λ at the cap (5000). About 2.5 s / step.

Seed 0, val, 2,000 fine-tune steps, two-level model with the detail EBM, w = 2:
| decoder | decoder limit ↓ | FID ↓ | joint acc | glasses flip / unintended |
|---|---|---|---|---|
| original | 37.7 | 55.35 | 0.85 | 0.91 / 0.27 |
| pixel only (p 0, adv 0) | 33.86 | 49.61 | 0.84 | 0.93 / 0.24 |
| PatchGAN (p 0, adv 0.5) | 38.53 | 52.83 | 0.81 | 0.95 / 0.24 |
| **VGG16 + PatchGAN (p 3000, adv 0.5)** | **27.17** | **39.83** | **0.85** | 0.96 / 0.24 |
- Part of the gain comes from more decoder training (control: −5.7). VGG16 + PatchGAN gives −9.8 more.
- The PatchGAN alone is worse than the control. With the perceptual loss it helps: the FID is the best of the project.
- Run dirs: `artifacts/runs/decft_spatial_s0_n2000_p{0_a0,0_a0.5,3000_a0.5}-*`. Seeds 1 and 2: running.

Seeds 1 and 2, same setting (p 3000, adv 0.5, 2,000 steps), val, w = 2:
| seed | FID before → after | decoder limit | joint acc |
|---|---|---|---|
| 0 | 55.35 → 39.83 | 27.17 | 0.847 |
| 1 | 54.15 → 42.33 | 30.40 (re-measured) | 0.857 |
| 2 | 53.73 → 41.88 | 29.37 | 0.858 |
| mean ± sd | 54.4 ± 0.8 → **41.4 ± 1.3** | 29.0 ± 1.7 | 0.85 ± 0.01 |
- Incident: `run_decft_spatial.sh` was edited (ADV_START) while `sh` was running it. After seed 1, `sh` read the
  changed file at the old offset: it truncated the seed 1 limit file and stopped (exit 127). Results of seed 1 were
  complete; the limit (30.4) had been read before. Re-measure queued. Rule: never edit a script a running job uses.

Longer fine-tune, seed 0, val, w = 2 (`ADV_START=500 scripts/run_decft_spatial.sh 0 val 6000 3000:1.0`):
| decoder | decoder limit | FID ↓ | joint acc | glasses flip / unintended |
|---|---|---|---|---|
| 2,000 steps, adv 0.5 | 27.17 | 39.83 | 0.847 | 0.96 / 0.24 |
| **6,000 steps, adv 1.0, discriminator from step 500** | **25.07** | **37.11** | 0.837 | 0.97 / 0.25 |
- Mean training losses per 1,000 steps: best at 3,000–4,000 (recon_nll −15,314, perceptual 0.364), then a little worse
  at 4,000–4,850 (−14,992, 0.400) while the adaptive weight rose (≈ 800 → 3,300). The final FID is still better.
- Two changes at once (steps and weight): their separate effects are not known. One seed only.

### NCP energy corrector of the detail level (2026-12-22/23, negative result)
Idea from NCP-VAE (Aneja et al., 2021): a critic tells real spatial latents (q(z|x), with the coarse image of the
real face) from samples of the two-level prior. exp(logit) estimates p_real / p_prior, so E = -logit corrects the
prior. Sampling: K full candidates per sample, one kept by SIR with weights exp(-E). New `src/facevae/models/ncp.py`,
`src/facevae/training/ncp.py`, `train-ncp`, `evaluate --critic --candidates`, `scripts/run_ncp.sh`.
- RED: `tests/test_stage15_ncp.py` → 3 failed (module missing). GREEN: 3 passed; full suite 105 passed.
- Smoke run on the real models (20 negatives, 20 steps): 24,184 positives, data ≈ 8 min on 1 thread. Works.
- Queued (unit `ncp-s0`, after `decft-long`): `scripts/run_ncp.sh 0 val 4` (10,000 negatives ≈ 50 min, K = 4).
- Note: SIR draws its own choice for y = 0 and y = 1, so the flip sweeps may change more than one label.

6,000-step decoder (p 3000, adv 1.0, from step 500) on seeds 1 and 2, val, w = 2:
| seed | FID: 2,000 steps → 6,000 steps | limit: 2,000 → 6,000 | joint acc | glasses flip / unintended |
|---|---|---|---|---|
| 0 | 39.83 → 37.11 | 27.17 → 25.07 | 0.837 | 0.97 / 0.25 |
| 1 | 42.33 → 39.88 | 30.40 → 28.66 | 0.863 | 0.95 / 0.27 |
| 2 | 41.88 → 40.23 | 29.37 → 27.05 | 0.858 | 0.96 / 0.26 |
| mean ± sd | 41.4 ± 1.3 → **39.1 ± 1.7** | 29.0 ± 1.7 → **26.9 ± 1.8** | 0.85 ± 0.01 | |

Result, seed 0, val, w = 2, 6,000-step decoder, same base noise (candidate 0 = the plain sample):
| prior | FID ↓ | joint acc | glasses flip / unintended | young flip | s / image |
|---|---|---|---|---|---|
| **plain two-level** | **37.11** | **0.837** | 0.97 / 0.25 | 0.81 | 0.29 |
| + NCP critic, SIR over K = 4 (ESS 2.36) | 38.51 | 0.799 | 0.93 / 0.30 | 0.74 | 1.55 |
- Critic: held-out balanced accuracy 0.69 at its best (step ≈ 1,100 of 3,000; later it overfits: held-out loss
  0.60 → 1.25). The best state is the one kept. Data: 24,184 positives, 10,000 negatives, ≈ 55 min.
- SIR makes the FID worse (+1.4) and label control worse (joint −0.04; Eyeglasses TPR 0.97 → 0.90), at 5× the cost.
  A possible reason (not tested): with guidance w = 2 the prior exaggerates the labels; the critic prefers the
  less typical, weaker-label candidates. The critic is weak (0.69), so its density ratio is noisy.
- Not kept. Seeds 1 and 2 not run.

## Best model on the test split, 3 seeds (2026-12-23)
Two-level model, detail EBM (10,000 steps, w = 2, Euler 50), spatial decoder fine-tuned 6,000 steps
(VGG16 3000 + PatchGAN 1.0 from step 500). No new training: the existing checkpoints were evaluated on test.
Command: `ADV_START=500 scripts/run_decft_spatial.sh <S> test 6000 3000:1.0`.

| seed | FID test ↓ | FID val | decoder limit test | joint acc | Smiling flip | glasses flip / unintended | Young flip |
|---|---|---|---|---|---|---|---|
| 0 | 38.31 | 37.11 | 24.10 | 0.836 | 0.91 | 0.96 / 0.27 | 0.81 |
| 1 | 41.47 | 39.88 | 27.76 | 0.865 | 0.95 | 0.95 / 0.26 | 0.78 |
| 2 | 40.90 | 40.23 | 26.62 | 0.852 | 0.95 | 0.95 / 0.26 | 0.79 |
| **mean ± sd** | **40.2 ± 1.7** | 39.1 ± 1.7 | 26.2 ± 1.9 | 0.85 ± 0.02 | 0.94 | 0.95 / 0.26 | 0.79 |

Test is 1.1 higher than val on average, within one seed sd. Previous best on test: 84.4 ± 0.8 (vector latent).
Summary: `artifacts/eval/decft_spatial_n6000_test_seeds_summary.json`.

## Autoguidance of the detail level (2026-12-23, IN PROGRESS)
Idea (Karras et al. 2024, "Guiding a diffusion model with a bad version of itself"): guide the good detail EBM with
a weaker one on the same latents, e_w = e_bad(y) + w (e_good(y) - e_bad(y)), instead of the unconditional energy.
Weak net: same architecture, hidden 64 (good: 128), 2,000 steps (good: 10,000).
Code: `Autoguided` (models/multiscale_energy.py), `cascade_prior(..., guide=)`, `evaluate --guide`,
`scripts/run_autoguide.sh <seed> <split> <w ...>`.
- RED: `tests/test_stage16_autoguidance.py`, 2 failed (`Autoguided` missing; `cascade_prior` has no `guide`).
- GREEN: 2 passed. Full suite 52 + 55 = 107 passed (two parallel halves, 7.9 min: they shared 4 cores).
Run: seed 0, val (units ag-s0, l3-s0). Same decoder (6,000 steps), 50 Euler steps, same noise:
| detail-level guidance, seed 0, val | FID ↓ | joint acc | Smiling / glasses / Young flip | glasses unintended | s / image |
|---|---|---|---|---|---|
| none (w = 1, control) | 37.15 | 0.820 | 0.92 / 0.96 / 0.79 | 0.28 | 0.17 |
| classifier-free, w = 2 (current) | 37.11 | 0.837 | — / 0.97 / 0.81 | 0.25 | 0.29 |
| **autoguidance, w = 1.25** | **35.16** | **0.850** | 0.93 / 0.96 / 0.80 | 0.27 | 0.23 |
| autoguidance, w = 1.5 | 35.43 | 0.863 | 0.93 / 0.97 / 0.79 | 0.29 | 0.23 |
| autoguidance, w = 2 | 43.24 | 0.862 | 0.93 / 0.96 / 0.79 | 0.32 | 0.23 |
| autoguidance, w = 2.5 | 60.15 | 0.834 | — | — | — |
- Classifier-free guidance does not change the FID here (37.15 vs 37.11); autoguidance lowers it by 2.0 and also
  improves the labels. The FID is very sensitive to w: above 1.5 it gets worse fast.
- 3 seeds, val (2026-12-24), weak net hidden 64, 2,000 steps, one per seed:
| guidance | FID val ↓ (seeds 0, 1, 2) | joint acc |
|---|---|---|
| classifier-free, w = 2 | 39.1 ± 1.7 (37.11, 39.88, 40.23) | 0.853 |
| autoguidance, w = 1.25 | 37.2 ± 1.8 (35.16, 38.65, 37.80) | 0.858 |
| **autoguidance, w = 1.5** | **37.1 ± 1.9** (35.43, 39.10, 36.85) | **0.865** |
- Every seed improves (w = 1.5: −1.7, −0.8, −3.4). w = 1.25 and 1.5 tie on FID; 1.5 controls labels a little better.
  Summary: `artifacts/eval/autoguide_val_seeds_summary.json`. Test split not run yet.
- Weak-net size, seed 0, val, 2,000 steps each (good net: hidden 128, 10,000 steps):
| weak net | FID w = 1.25 | FID w = 1.5 | joint acc (w = 1.5) | s / image |
|---|---|---|---|---|
| hidden 128 (only less training) | 35.40 | 35.33 | 0.861 | 0.29 |
| hidden 64 (used) | 35.16 | 35.43 | 0.863 | 0.23 |
| hidden 32 | **34.99** | 35.36 | **0.867** | **0.18** |
  All within 0.4 FID (noise). The weak net's size hardly matters here; the smallest one is the fastest.
- **Test split, 3 seeds (2026-12-25), weak net hidden 64, w = 1.5:**
| seed | FID test, CFG w = 2 | FID test, autoguidance | joint acc | Smiling / glasses / Young flip | glasses unintended |
|---|---|---|---|---|---|
| 0 | 38.31 | **36.89** | 0.842 | 0.91 / 0.95 / 0.78 | 0.29 |
| 1 | 41.47 | **40.61** | 0.860 | 0.94 / 0.93 / 0.78 | 0.28 |
| 2 | 40.90 | **37.88** | 0.867 | 0.94 / 0.95 / 0.77 | 0.28 |
| mean ± sd | 40.2 ± 1.7 | **38.5 ± 1.9** | 0.856 | 0.93 / 0.94 / 0.78 | 0.28 |
  Better on every seed (−1.4, −0.9, −3.0). Glasses change other labels a little more (0.28 vs 0.26).
  Summary: `artifacts/eval/autoguide_test_seeds_summary.json`. **New best model.**

## Third latent level, 32 × 32 (2026-12-23, code only)
Plan: CVAE with a 32×32×2 latent (`configs/cvae_spatial32.yaml`, 2,048 numbers), its decoder limit as go/no-go,
then decoder fine-tune and a level-3 detail EBM given the level-2 image (`train-ms-ebm --set base_checkpoint=<level-2
decoder>`: the training code already accepts any CVAE as base).
Code: grid 32 allowed; the prior net folds 32×32 to 8×8 (4×4 patches; 16×16 keeps 2×2, saved nets still load);
`cascade_prior(..., base_flow=)` stacks a level on any callable prior; `evaluate --root-checkpoint --root-prior
--root-guidance` runs three levels (level 2: 50 Euler steps, guidance `--base-guidance`, seed + 1).
- RED: `tests/test_stage17_grid32.py`, first 2 failed (grid 32 refused), then the 3-level test failed (no `base_flow`).
- GREEN: 3 passed. Full suite 63 + 47 = 110 passed (two halves, 1 thread each, 1 min).
- Level-3 CVAE, 32×32×2, seed 0, 6,000 steps (≈ 5 h incl. a ≈ 50 min pause): **decoder limit val 25.6**
  (16×16×4 before fine-tune: 37.7; after the 6,000-step fine-tune: 25.1). KL 1,423 nats, 2,048 active units.
  Caveat: the val MSE of the posterior **mean** rose after step 3,000 (0.0016 → 0.0077) while the sample NLL kept
  improving (−15,553 → −15,744): the decoder fits posterior samples, not the mean. The limit and the priors use samples.
  Go: next stages run (decoder fine-tune, level-3 EBM) after the autoguidance seeds.
- Level-3 decoder fine-tune (VGG16 3000 + PatchGAN 1.0 from step 500, 6,000 steps, ≈ 8.5 h at ≈ 5 s / step):
  **decoder limit val 22.2** (raw 25.6; 16×16 fine-tuned 25.1). The fine-tune gains less here (−3.4) than on the
  16×16 latent (−12.6). Next: level-3 detail EBM (10,000 steps) given the level-2 image.
- Level-3 detail EBM (10,000 steps, ≈ 5.2 h, 1.9 s / step: folding 32×32 to 8×8 kept the cost of level 2; final loss
  1,388). Three-level FID, seed 0, val (level 1 w = 3, level 2 CFG w = 2, 50 Euler steps per level):
| model, seed 0, val | FID ↓ | joint acc | Smiling / glasses / Young flip | high-freq. energy | s / image |
|---|---|---|---|---|---|
| **two levels, w = 1 (16×16, 6,000-step decoder)** | **37.15** | **0.820** | 0.92 / 0.96 / 0.79 | 0.020 | 0.17 |
| three levels, level-3 w = 1 | 45.29 | 0.791 | 0.89 / 0.93 / 0.77 | 0.016 | 0.38 |
| three levels, level-3 w = 2 | 45.49 | 0.794 | 0.89 / 0.93 / 0.77 | 0.016 | 0.49 |
  (real faces: high-frequency energy 0.028.)
- **Negative result:** the third level is worse by 8 FID points, although its decoder limit is better (22.2 vs 25.1).
  Sheet `artifacts/demo_level3_s0.png` (row 1: level-2 image, row 2: level-3 image given it): level 3 copies the
  level-2 face and adds no visible detail; it shifts colours and smears some faces. Likely cause (not tested): the
  level-3 prior does not match the 2,048-D posterior well enough, and the level-2 image already fixes what a
  32×32 latent could add. Not kept. Seeds 1 and 2 not run.

## Which level loses the FID? (2026-12-25, seed 0, val)
`scripts/diagnose_levels.py 0 val 1.5 <weak net>`: the same first 2,000 TRAIN faces (and their labels) for every row,
FID against the val faces, so no row sees the reference faces. Autoguidance w = 1.5 on level 2.
| row | level 1 | level 2 | FID ↓ |
|---|---|---|---|
| A | generated | generated | 35.1 |
| B | real (posterior of the vector CVAE) | generated | 33.9 |
| C | real | real (posterior of the spatial CVAE) = decoder limit | 25.4 |
| coarse image alone (level-1 reconstruction) | — | — | 80.2 |
- Level-1 prior costs 1.2 FID (A − B); **level-2 prior costs 8.5 (B − C)**; decoder + protocol 25.4 (floor 10.6).
- So the next gains must come from the detail (level-2) prior, not from level 1 or the decoder.
- Run time 26 min (unit diag-s0). Analysis script, no unit test (same kind as `decoder_ceiling.py`).

## Raw (non-EMA) weights for the detail EBM (2026-12-26)
Step 1 of the arena plan (`.arena/run-20261225-012958-s764539`): measure sampling noise and a training curve
without EMA bias. Evaluation loads EMA weights (decay 0.999); after 2,000 steps about 13.5 % of the EMA is still the
random initial net, so a 2,000-vs-10,000-step comparison with EMA would overstate the gain of training longer.
- Test first: `tests/test_stage18_raw_weights.py` (2 tests). RED: `load_multiscale` and `cascade_prior` had no
  EMA switch (`TypeError: cascade_prior() got an unexpected keyword argument 'fine_ema'`).
- Change: `load_multiscale(path, ema=True)`; `cascade_prior(..., fine_ema=True)` (fine and guide nets; base prior
  keeps EMA); `--no-ema` now reaches the multi-scale and two-level paths. GREEN: 2 passed; full suite 112 passed.
- Runs: `scripts/run_noise_curve.sh 0` (3 sampling seeds of the best model + raw 2,000 vs 10,000 steps, w = 1).
- Results (seed 0, val, 2,000 samples):
  - Sampling noise of the best model (autoguidance h64, w = 1.5), sampling seeds 0–3: 35.43, 35.24, 36.14, 35.49 →
    mean 35.6, sd 0.39. Screening gate = max(1.0, 2 × 0.39) = **1.0 FID**.
  - Training curve, raw weights, w = 1: 2,000 steps (h128) **44.0** → 10,000 steps **37.2** (−6.9 ≥ 5).
    Training the detail EBM longer probably still helps → a 20,000-step good net is justified (step 3).
  - Files: `artifacts/eval/noise_s0_ag_h64_w1.5_r{1,2,3}.json`, `curve_s0_raw_n{2000_h128,10000}_w1.json`.

## Weak-net length for autoguidance (2026-12-26, seed 0, val)
Step 2 of the arena plan, no new code: `STEPS=1000|5000 scripts/run_autoguide.sh 0 val 1.25 1.5` (hidden 64).
| weak net steps | w = 1.25 | w = 1.5 |
|---|---|---|
| 1,000 | 34.82 | 35.81 |
| 2,000 (current) | 35.16 | 35.43 |
| 5,000 | 35.71 | 34.84 |
- Best change vs the current model (35.43): −0.6 (5,000 steps, w = 1.5), below the 1.0 gate (sampling sd 0.39).
- No trend with length (better and worse cells on both sides). **Negative: keep the 2,000-step weak net.** Seeds 1–2 not run.
