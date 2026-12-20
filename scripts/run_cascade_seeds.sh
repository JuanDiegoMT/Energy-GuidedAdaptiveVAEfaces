#!/bin/sh
# Two-level model from zero for several seeds, one heavy job at a time: spatial CVAE -> detail level -> evaluation.
# usage: scripts/run_cascade_seeds.sh "<seeds>" <split> <steps> <kind:w ...>    example: "1 2" val 10000 ebm:1 ebm:2
# After a cut, run the same command again: finished parts are skipped and cut trainings continue.
set -e
SEEDS=$1; shift
PY=.venv/bin/python
for S in $SEEDS; do
  N=cvae_spatial_s$S
  D=$(ls -d artifacts/runs/$N-* 2>/dev/null || true)
  if [ -n "$D" ] && [ ! -f "$D/checkpoint.pt" ]; then  # cut before the first checkpoint: nothing to continue
    mkdir -p artifacts/aborted; mv "$D" artifacts/aborted/; D=
  fi
  if [ -z "$D" ]; then R=; else R="--resume $D/checkpoint.pt"; fi
  # samples.png is written after the last step, so it marks a finished training
  [ -n "$D" ] && [ -f "$D/samples.png" ] || $PY -m facevae.cli train --config configs/cvae_spatial.yaml \
    --set train.seed=$S --set name=$N $R
  scripts/run_cascade.sh $S "$@"
done
