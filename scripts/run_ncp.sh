#!/bin/sh
# NCP energy corrector of the detail level, seed S: train the critic (once), then evaluate the two-level model
# with K candidates per sample (SIR), on <split>, with the decoder DEC (default: the 6,000-step VGG16 + PatchGAN one).
# usage: scripts/run_ncp.sh <seed> <split> <K ...>     e.g. scripts/run_ncp.sh 0 val 4
set -e
S=$1; SPLIT=$2; shift 2
PY=.venv/bin/python
R=artifacts/runs
SP=$(ls -d $R/cvae_spatial_s$S-*)/checkpoint.pt
DEC=${DEC:-$(ls -d $R/decft_spatial_s${S}_n6000_p3000_a1.0_s500-*)/checkpoint.pt}
B=$(ls -d $R/decft_s${S}_n2000_p0-*)/checkpoint.pt
BP=$(ls -d $R/ms_ebm_s$S-*)/flow.pt
FP=$(ls -d $R/cascade_ebm_s${S}_n10000-*)/flow.pt
N=ncp_s$S
ls $R/$N-*/critic.pt >/dev/null 2>&1 || $PY -m facevae.cli train-ncp $SP $B $BP $FP --seed $S --name $N
C=$(ls -d $R/$N-*)/critic.pt
for K in "$@"; do
  $PY -m facevae.cli evaluate $DEC --classifier artifacts/classifier/classifier.pt --split $SPLIT --ms-ebm $FP \
    --base-checkpoint $B --base-prior $BP --base-guidance 3 --flow-steps 50 --guidance 2 --critic $C --candidates $K \
    --out artifacts/eval/${SPLIT}_cascade_ebm_s${S}_n10000_w2_$(basename $(dirname $DEC) | cut -d- -f1)_ncp_k$K.json
done
