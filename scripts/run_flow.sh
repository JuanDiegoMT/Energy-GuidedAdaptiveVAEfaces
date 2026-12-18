#!/bin/sh
# Latent flow-matching prior (CFG + EMA) on a frozen cvae_glasses_long seed. Picks nothing itself:
# usage: scripts/run_flow.sh <seed> <split> <guidance...>   (eval names: <split>_flow_s<seed>_w<g>.json)
set -e
S=$1; SPLIT=$2; shift 2
CLF=artifacts/classifier/classifier.pt
PY=.venv/bin/python
C=$(ls -d artifacts/runs/cvae_glasses_long_s$S-*)/checkpoint.pt
if [ "$S" = 0 ]; then E=ebm_glasses_long_s0; else E=ebm_cvae_glasses_long_s$S; fi
L=$(ls -d artifacts/runs/$E-*)/latent_cache.pt
ls -d artifacts/runs/flow_glasses_long_s$S-* >/dev/null 2>&1 || \
  $PY -m facevae.cli train-flow --config configs/flow.yaml --set cvae_checkpoint=$C --set latent_cache=$L \
    --set seed=$S --set name=flow_glasses_long_s$S
F=$(ls -d artifacts/runs/flow_glasses_long_s$S-*)/flow.pt
for W in "$@"; do
  $PY -m facevae.cli evaluate $C --classifier $CLF --split $SPLIT --flow $F --flow-steps 100 --guidance $W \
    --out artifacts/eval/${SPLIT}_flow_s${S}_w$W.json
done
