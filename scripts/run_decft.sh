#!/bin/sh
# Decoder fine-tune on cvae_glasses_long seed S, evaluated with that seed's flow prior (w = 3).
# usage: scripts/run_decft.sh <seed> <split> <steps> <perceptual weight...>
set -e
S=$1; SPLIT=$2; N=$3; shift 3
PY=.venv/bin/python
C=$(ls -d artifacts/runs/cvae_glasses_long_s$S-*)/checkpoint.pt
F=$(ls -d artifacts/runs/flow_glasses_long_s$S-*)/flow.pt
for W in "$@"; do
  R=decft_s${S}_n${N}_p$W
  ls -d artifacts/runs/$R-*/checkpoint.pt >/dev/null 2>&1 || \
    $PY -m facevae.cli finetune-decoder $C --steps $N --weight $W --seed $S --name $R
  $PY -m facevae.cli evaluate $(ls -d artifacts/runs/$R-*)/checkpoint.pt --classifier artifacts/classifier/classifier.pt \
    --split $SPLIT --flow $F --flow-steps 100 --guidance 3 --out artifacts/eval/${SPLIT}_$R.json
done
