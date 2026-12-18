#!/bin/sh
# Next step (2026-12-18): Eyeglasses levers A (longer) and B (sharper sigma), then EBM on the wide decoder x3 seeds.
# Strictly one heavy job at a time.
set -e
CLF=artifacts/classifier/classifier.pt
PY=.venv/bin/python
for c in cvae_glasses_long cvae_glasses_sharp; do
  $PY -m facevae.cli train --config configs/$c.yaml --set name=${c}_s0
  C=$(ls -d artifacts/runs/${c}_s0-*)/checkpoint.pt
  $PY -m facevae.cli evaluate $C --classifier $CLF --split test --out artifacts/eval/test_${c}_s0.json
  $PY scripts/diag_condition_use.py $C $CLF > artifacts/eval/diag_${c}_s0.json
done
W0=$(ls -d artifacts/runs/cvae_wide-2*)/checkpoint.pt
for s in 0 1 2; do
  if [ $s = 0 ]; then C=$W0; else C=$(ls -d artifacts/runs/cvae_wide_s$s-*)/checkpoint.pt; fi
  $PY -m facevae.cli train-ebm --config configs/ebm.yaml --set cvae_checkpoint=$C --set seed=$s --set name=ebm_wide_s$s
  E=$(ls -d artifacts/runs/ebm_wide_s$s-*)/energy.pt
  $PY -m facevae.cli evaluate $C --classifier $CLF --split test --energy $E --langevin-steps 300 \
    --out artifacts/eval/test_cvae_wide_ebm300_s$s.json
done
