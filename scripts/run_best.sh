#!/bin/sh
# Combined recipe (wide + oversample + 6000 steps), seed 0, and 2 more seeds of cvae_glasses_long; each + EBM.
# Usage: scripts/run_best.sh [pid of an already running cvae_best_s0 training to wait for]
set -e
CLF=artifacts/classifier/classifier.pt
PY=.venv/bin/python
finish() {  # $1 = run prefix, $2 = seed, $3 = eval name
  C=$(ls -d artifacts/runs/$1-*)/checkpoint.pt
  $PY -m facevae.cli evaluate $C --classifier $CLF --split test --out artifacts/eval/test_$3.json
  $PY scripts/diag_condition_use.py $C $CLF > artifacts/eval/diag_$3.json
  $PY -m facevae.cli train-ebm --config configs/ebm.yaml --set cvae_checkpoint=$C --set seed=$2 --set name=ebm_$3
  $PY -m facevae.cli evaluate $C --classifier $CLF --split test --energy $(ls -d artifacts/runs/ebm_$3-*)/energy.pt \
    --langevin-steps 300 --out artifacts/eval/test_$3_ebm300.json
}
if [ -n "$1" ]; then while kill -0 $1 2>/dev/null; do sleep 15; done
else $PY -m facevae.cli train --config configs/cvae_best.yaml --set name=cvae_best_s0; fi
finish cvae_best_s0 0 cvae_best_s0
for s in 1 2; do
  $PY -m facevae.cli train --config configs/cvae_glasses_long.yaml --set train.seed=$s --set name=cvae_glasses_long_s$s
  finish cvae_glasses_long_s$s $s cvae_glasses_long_s$s
done
