# Evaluation protocol (Stage 6) — frozen 2026-12-17 before any test-split run

Code: `src/facevae/evaluation/protocol.py`, command `facevae evaluate`.

- Data: `data/celebahq64/manifest.csv` (sha256 `ec6d4406…56b2c3`), identity-disjoint split.
  Development and selection use **val**. **test** is run once per final model, after this file is frozen.
- Generated samples: n = 2,000, z ~ N(0, I) with seed 0 (same z for every model of the same latent size).
  Conditional models: y = labels of the first 2,000 images of the evaluated split, in manifest order
  (matched attribute distribution, includes rare combinations at their natural rate).
- EBM rung: same z as the start of the chain, ULA on U = 0.5||z||² + E(z,y), T = 1, fixed steps/step size
  recorded in the result; noise seed 0.
- Reconstruction: posterior-mean MSE per pixel value; -ELBO terms with fixed noise (seed 1234), σ = 0.1.
- FID: pytorch-fid InceptionV3 (pool3, 2048-d, `pt_inception-2015-12-05`). 64 → 299 bilinear
  (align_corners=False), [0,1] → [-1,1]. Fréchet distance computed with the pytorch-fid formula
  (local copy, because pytorch-fid 0.3.0 calls a SciPy option that was removed). Reference = all real
  images of the split (val 2,955; test 2,853), features cached by manifest hash + split.
  FID with 2,000 samples is biased upward. Compare only numbers from this protocol.
- Attribute fidelity: independent CNN classifier trained here on train only (deviation: no pretrained
  CelebA classifier was available offline), selected on val mean balanced accuracy. Its reliability on real
  images is reported; an unreliable attribute limits conclusions for that attribute.
- Flip sweeps (500 z): set attribute k to 0 and 1 with the same z and the other labels from data.
  flip_success = both images classified as requested; unintended_change = rate other attributes' predicted
  labels change.
- Cost: seconds per generated image on this CPU (i5-1135G7, 8 threads).
- Seeds: ONE training seed per model (CPU budget). Differences smaller than run-to-run noise cannot be
  separated; this is a stated limitation.
