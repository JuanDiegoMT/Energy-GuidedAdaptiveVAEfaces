#!/bin/sh
# Autoguidance of the detail level, seed S: train a weaker detail EBM (once; HIDDEN, default 64, and STEPS, default
# 2000, vs 128 and 10,000 for the good one), then evaluate the two-level model guided by it with weight w, on <split>,
# with the decoder DEC (default: the 6,000-step VGG16 + PatchGAN one).
# usage: scripts/run_autoguide.sh <seed> <split> <w ...>     e.g. scripts/run_autoguide.sh 0 val 1.5 2 2.5
set -e
S=$1; SPLIT=$2; shift 2
PY=.venv/bin/python
R=artifacts/runs
H=${HIDDEN:-64}; N=${STEPS:-2000}
SP=$(ls -d $R/cvae_spatial_s$S-*)/checkpoint.pt
DEC=${DEC:-$(ls -d $R/decft_spatial_s${S}_n6000_p3000_a1.0_s500-*)/checkpoint.pt}
B=$(ls -d $R/decft_s${S}_n2000_p0-*)/checkpoint.pt
BP=$(ls -d $R/ms_ebm_s$S-*)/flow.pt
FP=$(ls -d $R/cascade_ebm_s${S}_n10000-*)/flow.pt
W=weak_ebm_s${S}_h${H}_n$N
ls $R/$W-*/flow.pt >/dev/null 2>&1 || $PY -m facevae.cli train-ms-ebm --config configs/cascade.yaml \
  --set cvae_checkpoint=$SP --set base_checkpoint=$B --set kind=energy --set seed=$S --set name=$W \
  --set hidden=$H --set max_steps=$N --set ckpt_every=100 --set resume=$(ls $R/$W-*/resume.pt 2>/dev/null || echo '""')
G=$(ls -d $R/$W-*)/flow.pt
for X in "$@"; do
  $PY -m facevae.cli evaluate $DEC --classifier artifacts/classifier/classifier.pt --split $SPLIT --ms-ebm $FP \
    --base-checkpoint $B --base-prior $BP --base-guidance 3 --flow-steps 50 --guidance $X --guide $G \
    --out artifacts/eval/${SPLIT}_cascade_ebm_s${S}_n10000_$(basename $(dirname $DEC) | cut -d- -f1)_ag_h${H}_n${N}_w$X.json
done
