#!/bin/sh
# Step 1 of the arena plan (seed 0, val), one job at a time:
# (a) sampling noise: the best model (autoguidance w = 1.5, weak net h64 n2000) with sampling seeds 1, 2, 3
#     (seed 0 is the existing 35.43 file);
# (b) training curve without EMA bias: raw weights (--no-ema), no guidance (w = 1), detail EBM after
#     2,000 steps (weak_ebm h128 n2000, same width) vs 10,000 steps (cascade_ebm n10000).
# usage: scripts/run_noise_curve.sh [seed]
set -e
S=${1:-0}
PY=.venv/bin/python
R=artifacts/runs
DEC=$(ls -d $R/decft_spatial_s${S}_n6000_p3000_a1.0_s500-*)/checkpoint.pt
B=$(ls -d $R/decft_s${S}_n2000_p0-*)/checkpoint.pt
BP=$(ls -d $R/ms_ebm_s$S-*)/flow.pt
FP=$(ls -d $R/cascade_ebm_s${S}_n10000-*)/flow.pt
G=$(ls -d $R/weak_ebm_s${S}_h64_n2000-*)/flow.pt
W2=$(ls -d $R/weak_ebm_s${S}_h128_n2000-*)/flow.pt
E="$PY -m facevae.cli evaluate $DEC --classifier artifacts/classifier/classifier.pt --split val --base-checkpoint $B \
  --base-prior $BP --base-guidance 3 --flow-steps 50"
O=artifacts/eval
for K in 1 2 3; do
  F=$O/noise_s${S}_ag_h64_w1.5_r$K.json
  [ -f $F ] || $E --ms-ebm $FP --guide $G --guidance 1.5 --seed $K --out $F
done
F=$O/curve_s${S}_raw_n2000_h128_w1.json
[ -f $F ] || $E --ms-ebm $W2 --guidance 1 --no-ema --out $F
F=$O/curve_s${S}_raw_n10000_w1.json
[ -f $F ] || $E --ms-ebm $FP --guidance 1 --no-ema --out $F
