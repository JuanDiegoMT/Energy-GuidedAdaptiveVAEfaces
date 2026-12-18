#!/bin/sh
# Multi-scale latent EBM on cvae_glasses_long seed S, decoded with the fine-tuned decoder of that seed.
# usage: scripts/run_ms_ebm.sh <seed> <split> <w:mcmc:scale ...>   e.g. 3:0:0.2 = guidance 3, no MALA
# Special spec "old" = the single-scale EBM (300 ULA steps) on the same decoder.
set -e
S=$1; SPLIT=$2; shift 2
PY=.venv/bin/python
C=$(ls -d artifacts/runs/cvae_glasses_long_s$S-*)/checkpoint.pt
D=$(ls -d artifacts/runs/decft_s${S}_n2000_p0-*)/checkpoint.pt
if [ "$S" = 0 ]; then E=ebm_glasses_long_s0; else E=ebm_cvae_glasses_long_s$S; fi
E=$(ls -d artifacts/runs/$E-*)
ls -d artifacts/runs/ms_ebm_s$S-*/flow.pt >/dev/null 2>&1 || \
  $PY -m facevae.cli train-ms-ebm --config configs/ms_ebm.yaml --set cvae_checkpoint=$C --set latent_cache=$E/latent_cache.pt \
    --set seed=$S --set name=ms_ebm_s$S
M=$(ls -d artifacts/runs/ms_ebm_s$S-*)/flow.pt
ev() { $PY -m facevae.cli evaluate $D --classifier artifacts/classifier/classifier.pt --split $SPLIT "$@"; }
for X in "$@"; do
  if [ "$X" = old ]; then ev --energy $E/energy.pt --langevin-steps 300 --out artifacts/eval/${SPLIT}_msebm_s${S}_old.json
  else
    W=${X%%:*}; R=${X#*:}; K=${R%%:*}; H=${R#*:}
    ev --ms-ebm $M --flow-steps 100 --guidance $W --mcmc $K --mcmc-scale $H --out artifacts/eval/${SPLIT}_msebm_s${S}_w${W}_k${K}_h$H.json
  fi
done
