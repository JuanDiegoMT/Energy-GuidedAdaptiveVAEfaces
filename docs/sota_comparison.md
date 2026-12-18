# State of the art in face generation vs this project (2026-12-18)

## Read this first: the numbers are not directly comparable
- **Our FID:** 2,000 generated images vs the CelebAMask-HQ **test** split (2,853 real images), 64×64,
  pytorch-fid InceptionV3. FID from 2,000 samples is biased **upward** by a large amount compared with the
  usual 50,000-sample FID. Real-vs-real FID at this sample size is not 0.
- **Published FID:** usually 50,000 samples vs the **training** set (CelebA 64×64, about 200k images), or
  CelebA-HQ at 256×256.
- **Budget:** our models train for minutes on a 4-core laptop CPU (6,000 steps, ≈ 1 M parameters).
  Published models train for days on many GPUs with 10–1,000× more parameters.
- So the table below shows **the order of magnitude of the gap**, not a ranking.

## Published results (cited)
| family | model | data / resolution | FID ↓ | source |
|---|---|---|---|---|
| Plain VAE | VAE (as baseline in LEBM paper) | CelebA 64 | 65.75 | [Pang et al. 2020, LEBM](https://arxiv.org/pdf/2006.08205) |
| Latent EBM prior | LEBM (EBM prior on a generator latent) | CelebA 64 | 37.87 | [Pang et al. 2020](https://arxiv.org/pdf/2006.08205) |
| Hierarchical VAE | NVAE (as baseline in EVaLP) | CelebA 64 | 15.69 | [EVaLP 2025](https://arxiv.org/pdf/2510.00260) |
| Hierarchical VAE + EBM prior | NCP-VAE (1 level) / EVaLP | CelebA 64 | 15.0 / 13.71 | [EVaLP 2025](https://arxiv.org/pdf/2510.00260) |
| VAE + EBM in pixel space | VAEBM | CelebA-HQ 256 | (NVAE 45.11 baseline) | [Xiao et al. 2020](https://arxiv.org/pdf/2010.00654) |
| Diffusion (pixel) | DDIM, 100 / 1,000 steps | CelebA 64 | ≈ 6.5 / ≈ 3.5 | [DDIM](https://arxiv.org/pdf/2010.02502), values as cited in [PNDM](https://arxiv.org/pdf/2202.09778) |
| Latent score model | LSGM (diffusion in a VAE latent) | CelebA-HQ 256 | 7.22 | [Vahdat et al. 2021](https://arxiv.org/abs/2106.05931) |
| Latent diffusion | LDM-4, 200 DDIM steps | CelebA-HQ 256 | 5.11 | [Rombach et al. 2022](https://arxiv.org/abs/2112.10752) |
| Flow matching | flow matching on CelebA 64 (ablations) | CelebA 64 | single digits | [Weighting/parameterization study 2026](https://arxiv.org/pdf/2603.06454), [Flow matching in latent space](https://arxiv.org/pdf/2307.08698) |

Values marked "as cited" come from a later paper's table. Check the original table before you quote them.

## Our models (test split, 2,000 samples, 3 seeds unless stated)
| model | FID ↓ |
|---|---|
| CVAE, 3,000 steps | 326.7 ± 20.7 |
| CVAE, glasses oversampled, 6,000 steps | 233.9 ± 2.3 |
| … + latent EBM prior (300 Langevin steps) | 146.6 ± 1.4 |
| … + latent flow-matching prior, w = 1 | 89.9 ± 0.9 |
| … + latent flow-matching prior + CFG, w = 3 | **88.5 ± 0.1** |

## What the state of the art does that we do not, and what is CPU-feasible
| SOTA idea | where | CPU-feasible here? | action |
|---|---|---|---|
| Learned prior in the VAE latent (diffusion / score / flow) instead of N(0, I) | LSGM, LDM, NCP-VAE | **yes**: the latent is only 64-D | **done**: rectified-flow prior on the frozen CVAE latent |
| Classifier-free guidance for conditional control | LDM, modern diffusion | **yes**: one extra forward pass | **done**: y dropped with p = 0.1; guided velocity |
| EMA of weights for sampling | DDPM, LDM, StyleGAN | **yes** | **done** (decay 0.999) |
| Deterministic ODE sampler with few steps | DDIM, flow matching | yes | done: Euler, 100 steps |
| Perceptual / adversarial decoder loss (sharper images) | LDM autoencoder, VQGAN | partly: needs a pretrained net download or a GAN | not done |
| Hierarchical latents (many latent groups) | NVAE | no: too slow on CPU | not done |
| Pixel-space diffusion U-Net | DDPM, DDIM | no: days of GPU | not done |
| Much longer training, more parameters | all | no | not done |

The main remaining gap is the **decoder**: our images are blurry (Gaussian likelihood, small CNN). A better
latent prior fixes "which faces" but not "how sharp". LDM and VQGAN solve sharpness with perceptual and
adversarial losses on the autoencoder.

## Result of the SOTA-inspired change
The latent flow prior (LSGM / LDM idea) lowered our FID from 146.6 (EBM) to 88.5 and fixed the eyeglasses
control (flip 0.12 → 0.85). Details: `docs/evidence/stage3_6.md`, last section. The gap to published numbers
is still large; the decoder (blur) is now the main limit.
