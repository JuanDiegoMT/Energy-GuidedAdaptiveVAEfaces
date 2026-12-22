#!/bin/sh
# Decoder-only fine-tune of the spatial CVAE (encoder frozen: the detail EBM stays valid), then the decoder limit
# and the two-level model with the detail EBM (w = 2) on <split>.
# usage: scripts/run_decft_spatial.sh <seed> <split> <steps> <perceptual:adversarial ...>   e.g. 0:0 0:0.5 3000:0.5
set -e
S=$1; SPLIT=$2; N=$3; shift 3
PY=.venv/bin/python
C=$(ls -d artifacts/runs/cvae_spatial_s$S-*)/checkpoint.pt
for X in "$@"; do
  P=${X%%:*}; A=${X#*:}; R=decft_spatial_s${S}_n${N}_p${P}_a$A
  ls artifacts/runs/$R-*/checkpoint.pt >/dev/null 2>&1 || \
    $PY -m facevae.cli finetune-decoder $C --steps $N --weight $P --adv-weight $A --seed $S --name $R
  D=$(ls -d artifacts/runs/$R-*)/checkpoint.pt
  [ -f artifacts/eval/ceiling_${SPLIT}_$R.json ] || $PY scripts/decoder_ceiling.py $SPLIT $D > artifacts/eval/ceiling_${SPLIT}_$R.json
  SPATIAL=$D TAG=$R scripts/run_cascade.sh $S $SPLIT 10000 ebm:2
done
