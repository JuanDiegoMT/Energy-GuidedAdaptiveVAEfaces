#!/bin/sh
# Stage 6, val split only: choose the Langevin step count for the EBM rung (0 = plain CVAE).
set -e
C=$(ls -d artifacts/runs/cvae-2*)/checkpoint.pt
E=$(ls -d artifacts/runs/ebm-*)/energy.pt
CLF=artifacts/classifier/classifier.pt
.venv/bin/python -m facevae.cli evaluate $C --classifier $CLF --split val --out artifacts/eval/val_cvae.json
for s in 100 300; do
  .venv/bin/python -m facevae.cli evaluate $C --classifier $CLF --energy $E --langevin-steps $s --split val \
    --out artifacts/eval/val_cvae_ebm$s.json
done
