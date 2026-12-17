# Evidence: Stage 0 and Stage 1 slice (2026-12-17)

Environment: Windows 11, Python 3.11.9, torch 2.9.1+cpu, torchvision 0.24.1+cpu, numpy 1.26.4, Pillow 11.3.0, pytest 8.4.2. CUDA: not available.

## RED
Command: `python -m pytest -q` with tests written and only empty `facevae` package `__init__` files.
Result: 5 collection errors, each `ModuleNotFoundError: No module named 'facevae.<module>'` for the module under test
(the `facevae` package itself imported). Missing behaviour = the implementation modules.
Limit: this is RED by missing module, not by a failing assertion.

## GREEN
Command: `python -m pytest -q` → `23 passed in 18.74s`.

| Test file | Requirements |
|---|---|
| test_losses.py | KL = torch.distributions reference; NLL = Normal.log_prob sum and = SSE/(2σ²)+const; β scales only KL |
| test_vae.py | shapes, [0,1] output, injected-noise reparam, finite nonzero grads in encoder+decoder, batch 1, seeded sampling, bad shape error |
| test_manifest.py | −1/+1 conversion, roundtrip, stable hash, duplicate/missing/size/non-RGB/identity-leak detection, reproducible identity split |
| test_data_sources.py | batch contract, attribute order, unknown attribute error, CelebA/mapping/identity parsers, join report, duplicate idx rejected |
| test_training.py | strict config, **exact resume** (3+3 steps = 6 steps, all weights equal), tiny-subset MSE drops >30 %, CLI journey |

## Smoke run (synthetic fixture, not faces)
- `make-synthetic --n 256` → splits train 192 / val 32 / test 32 (identity-disjoint), validation ok.
- `train --config configs/smoke_synthetic.yaml` (200 steps, batch 8, latent 16) → 10.1 s wall time.
  Run: `artifacts/runs/smoke_synthetic-20261217T045724Z-cb8218/`.
  Val at step 100 → 200: loss 3116 → −968 nats/img, posterior-mean MSE 0.0324 → 0.0260, active units 16/16.
  Reconstructions are blurry but follow colour, glasses and mouth. No non-finite values.
- Benchmark: baseline config (latent 64, 2.17 M params, batch 64) 20 steps ≈ 5.0 s → ≈ 0.25 s/step CPU.

## Not done / gaps
- No real data. Real-data validation, pilot training and every face-quality claim: **blocked**.
- Coverage tool not installed; not measured. GPU path untested (no GPU).
