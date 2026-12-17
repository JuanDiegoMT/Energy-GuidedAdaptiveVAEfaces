# Project state

Updated: 2026-12-17.

## Milestone
Stage 0 done on the synthetic fixture. Stage 1 baseline VAE implemented and smoke-tested on CPU.
Real-data work is **blocked** (see Blockers).

## Environment (verified)
Windows 11 · Python 3.11.9 (`python` on PATH) · torch 2.9.1+cpu · i7-1165G7, 15.8 GB RAM · Intel Iris Xe, **no CUDA** ·
**3.8 GB free on C:** · TensorFlow install broken (not needed).
Related older project: `C:\Users\juand\Downloads\energy-guided-vae` (separate, not modified).

## Verified commands
- `python -m pytest -q` → 23 passed, ≈19 s.
- `$env:PYTHONPATH="src"; python -m facevae.cli train --config configs/smoke_synthetic.yaml` → 200 steps, 10 s.
  Run: `artifacts/runs/smoke_synthetic-20261217T045724Z-cb8218/`.
- Baseline config: ≈0.25 s/step at batch 64 on CPU.

## Decisions
docs/decisions/0001 (manifest, join, splits), 0002 (likelihood, reductions).

## Blockers
1. Data: need CelebA-HQ images + mapping (`idx → orig_file`) + `list_attr_celeba.txt` (+ `identity_CelebA.txt`).
   Needs acceptance of CelebA non-commercial terms by the person.
2. Disk: 3.8 GB free is not enough for CelebAMask-HQ zip (~3 GB) plus extraction and cache. Need ≈8 GB free or another drive.
3. Compute budget for pilot/full runs not stated (CPU only).

## Next task
When data exists: `prepare-celebahq` → `validate-manifest` → audit counts → pilot `train --config configs/baseline.yaml` (2,000 steps ≈ 9 min CPU).
Without data: Stage 2 β-VAE code (config ladder, traversal command) and Stage 4 sampler test on a Gaussian potential can start.
