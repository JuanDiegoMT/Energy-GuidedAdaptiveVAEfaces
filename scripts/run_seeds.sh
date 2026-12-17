#!/bin/sh
# Extra training seeds for CVAE and CVAE + EBM (same configs, 3,000 / 1,500 steps), then test evaluation.
# One heavy job at a time (RAM).
set -e
CLF=artifacts/classifier/classifier.pt
for s in 1 2; do
  .venv/bin/python -m facevae.cli train --config configs/cvae.yaml --set train.seed=$s --set name=cvae_s$s
  C=$(ls -d artifacts/runs/cvae_s$s-*)/checkpoint.pt
  .venv/bin/python -m facevae.cli train-ebm --config configs/ebm.yaml --set cvae_checkpoint=$C --set seed=$s --set name=ebm_s$s
  E=$(ls -d artifacts/runs/ebm_s$s-*)/energy.pt
  .venv/bin/python -m facevae.cli evaluate $C --classifier $CLF --split test --out artifacts/eval/test_cvae_s$s.json
  .venv/bin/python -m facevae.cli evaluate $C --classifier $CLF --split test --energy $E --langevin-steps 300 \
    --out artifacts/eval/test_cvae_ebm300_s$s.json
done
