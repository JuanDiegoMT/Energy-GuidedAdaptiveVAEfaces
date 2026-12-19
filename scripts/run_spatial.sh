#!/bin/sh
# Priors on the spatial CVAE of seed S. usage: scripts/run_spatial.sh <seed> <split> <kind:w ...>   kind = flow | ebm
set -e
S=$1; SPLIT=$2; shift 2
PY=.venv/bin/python
C=$(ls -d artifacts/runs/cvae_spatial_s$S-*)/checkpoint.pt
for X in "$@"; do
  K=${X%%:*}; W=${X#*:}; N=${K}_spatial_s$S
  if [ "$K" = ebm ]; then KIND=energy; OPT=--ms-ebm; else KIND=velocity; OPT=--flow; fi
  ls artifacts/runs/$N-*/flow.pt >/dev/null 2>&1 || $PY -m facevae.cli train-ms-ebm --config configs/ms_ebm_spatial.yaml \
    --set cvae_checkpoint=$C --set kind=$KIND --set seed=$S --set name=$N
  $PY -m facevae.cli evaluate $C --classifier artifacts/classifier/classifier.pt --split $SPLIT $OPT $(ls artifacts/runs/$N-*/flow.pt) \
    --flow-steps 100 --guidance $W --out artifacts/eval/${SPLIT}_${N}_w$W.json
done
