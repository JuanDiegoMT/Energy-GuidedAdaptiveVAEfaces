#!/bin/sh
# Follow-ups, one heavy job at a time: y at every decoder layer (Eyeglasses), balanced routing x3 seeds,
# capacity-matched control seeds 1-2. Then test evaluation (frozen protocol).
set -e
CLF=artifacts/classifier/classifier.pt
tr() { .venv/bin/python -m facevae.cli train --config configs/$1.yaml --set train.seed=$2 --set name=$1_s$2; }
ev() { .venv/bin/python -m facevae.cli evaluate $(ls -d artifacts/runs/$1_s$2-*)/checkpoint.pt --classifier $CLF \
       --split test --out artifacts/eval/test_$1_s$2.json; }
tr cvae_ydeep 0; ev cvae_ydeep 0
for s in 0 1 2; do tr cvae_routed_bal $s; ev cvae_routed_bal $s; done
for s in 1 2; do tr cvae_wide $s; ev cvae_wide $s; done
