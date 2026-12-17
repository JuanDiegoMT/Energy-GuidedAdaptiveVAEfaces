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
   CelebA terms: ACCEPTED by the student on 2026-12-17 (non-commercial learning use only, no redistribution).
2. Disk: this PC (3.8 GB free) is too small. Decision 2026-12-17: the student continues on ANOTHER PC with Claude. Do not download CelebA on this PC.
3. On the new PC: recheck GPU, disk and Python (`python -m facevae.cli env`), then ask for a compute budget.

## Next task
When data exists: `prepare-celebahq` → `validate-manifest` → audit counts → pilot `train --config configs/baseline.yaml` (2,000 steps ≈ 9 min CPU).
Without data: Stage 2 β-VAE code (config ladder, traversal command) and Stage 4 sampler test on a Gaussian potential can start.
