# State of the art in face generation vs this project (2026-12-18, updated 2026-12-23)

## Read this first: the numbers are not directly comparable
- **Our FID:** 2,000 generated images vs the CelebAMask-HQ **test** split (2,853 real images), 64×64.
  A small sample biases FID **upward**. Floor of this protocol: 2,000 real val faces vs the test split give
  **10.6** (different people, same data source). A perfect generator would score near that, not 0.
- **Published FID:** usually 50,000 samples vs the training set, on CelebA 64×64 (≈ 200k images) or
  CelebA-HQ at 256×256. Crops and resizing also differ.
- **Budget:** our generator has 1.0 M decoder + 0.6 M flow parameters and trains in about 30 min on a laptop CPU.
  LDM-4 on CelebA-HQ has 274 M parameters and uses GPUs.
- So the table shows **the order of magnitude of the gap**, not a ranking.

## Published results (each value read in the table of the cited paper, 2026-12-18)
| family | model | data / resolution | FID ↓ | read in |
|---|---|---|---|---|
| VAE, one latent vector | VAE | CelebA 64 | 48.73 (65.75 in LEBM paper) | [EVaLP](https://arxiv.org/pdf/2510.00260) Table 2, [LEBM](https://arxiv.org/pdf/2006.08205) |
| same + learned prior | NCP-VAE / **latent flow** / EVaLP | CelebA 64 | 41.30 / **39.90** / 38.96 | EVaLP Table 2 |
| same + latent EBM | LEBM (MCMC) | CelebA 64 | 37.87 | LEBM; EVaLP |
| Hierarchical VAE | NVAE | CelebA 64 | 15.69 | EVaLP |
| same + learned prior | EVaLP / NCP-VAE (all groups) | CelebA 64 | 13.71 / 5.25 | EVaLP |
| VAE + pixel EBM | VAEBM | CelebA 64 / HQ 256 | 5.31 / 20.38 | [VAEBM](https://arxiv.org/pdf/2010.00654) |
| Pixel diffusion | DDIM, 100 / 1,000 steps | CelebA 64 | 6.53 / 3.51 | [PNDM](https://arxiv.org/pdf/2202.09778) |
| Latent score model | LSGM | CelebA-HQ 256 | 7.22 | [LDM](https://arxiv.org/pdf/2112.10752) Table 1 |
| Latent diffusion | LDM-4, 500 steps | CelebA-HQ 256 | 5.11 | LDM Table 1 |
| Latent flow matching | LFM (DiT-L/2) | CelebA-HQ 256 | 5.26 | [LFM](https://arxiv.org/pdf/2307.08698) Table 1 |

The closest family to ours is "one latent vector + learned prior" (≈ 38–41). These models are also far from
diffusion (≈ 3–7): one small latent vector cannot store fine detail. This is not an exhaustive survey.

## Our models (test split, 2,000 samples, 3 seeds unless stated)
| model | FID ↓ |
|---|---|
| CVAE, 3,000 steps | 326.7 ± 20.7 |
| CVAE, glasses oversampled, 6,000 steps | 233.9 ± 2.3 |
| … + latent EBM prior (300 Langevin steps) | 146.6 ± 1.4 |
| … + latent flow-matching prior, w = 1 | 89.9 ± 0.9 |
| … + latent flow-matching prior + CFG, w = 3 | 88.5 ± 0.1 |
| … + decoder fine-tune (pixel loss) | **84.9 ± 0.9** |
| … multi-scale EBM instead of the flow, + decoder fine-tune | **84.4 ± 0.8** |
| … + decoder fine-tune with VGG16 perceptual loss (1 seed) | 91.1 |
| two levels: + 16×16×4 spatial latent with a detail EBM (w = 2), val only | 54.4 ± 0.8 (val) |
| … + spatial decoder fine-tune, VGG16 + PatchGAN, 6,000 steps | 40.2 ± 1.7 |
| … + autoguidance of the detail EBM (**current best**) | **38.5 ± 1.9** |
| latents of real test faces through that decoder (its limit) | 26.2 ± 1.9 |

## What the state of the art does that we do not, and what is CPU-feasible
| SOTA idea | where | CPU-feasible here? | action |
|---|---|---|---|
| Learned prior in the VAE latent (diffusion / score / flow) instead of N(0, I) | LSGM, LDM, NCP-VAE | **yes**: the latent is only 64-D | **done**: rectified-flow prior on the frozen CVAE latent |
| Classifier-free guidance for conditional control | LDM, modern diffusion | **yes**: one extra forward pass | **done**: y dropped with p = 0.1; guided velocity |
| EMA of weights for sampling | DDPM, LDM, StyleGAN | **yes** | **done** (decay 0.999) |
| Deterministic ODE sampler with few steps | DDIM, flow matching | yes | done: Euler, 100 steps |
| Perceptual decoder loss | LDM autoencoder, VQGAN | yes, slow (VGG16) | **done**: alone it gave a worse FID; with PatchGAN it is the biggest gain (54.4 → 39.1 val) |
| Adversarial decoder loss | LDM autoencoder, VQGAN | yes, decoder only (≈ 7 h / seed) | **done**: PatchGAN, hinge loss, adaptive weight |
| Spatial latent instead of one vector | LDM, LSGM | yes | **done**: 16×16×4 latent, conditioned on the coarse face |
| Hierarchical latents (many latent groups) | NVAE | partly: 2 levels done | 2 levels done; 3rd level (32×32) planned |
| Energy corrector on the prior (NCP) | NCP-VAE | yes | tried: no gain (seed 0 val 38.5 vs 37.1) |
| Pixel-space diffusion U-Net | DDPM, DDIM | no: days of GPU | not done |
| Much longer training, more parameters | all | no | not done |

Until 2026-12-18 the main gap was the **decoder** (blur). The spatial latent and the VGG16 + PatchGAN decoder
fixed most of it (84.4 → 40.2 on test). Now both parts limit the FID: the decoder limit is 26.2, and the prior
adds about 14 more. Our 40.2 sits in the "VAE + learned prior" range (38–41), still far from hierarchical VAEs
with a learned prior (5–14) and diffusion (3.5–7). The protocols differ, so this is only an order of magnitude.

## Result of the SOTA-inspired change
The latent flow prior (LSGM / LDM idea) lowered our FID from 146.6 (EBM) to 88.5 and fixed the eyeglasses
control (flip 0.12 → 0.85). Details: `docs/evidence/stage3_6.md`, last section. The gap to published numbers
is still large; the decoder (blur) is now the main limit.
