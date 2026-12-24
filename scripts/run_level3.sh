#!/bin/sh
# Third latent level (32 x 32 x 2), seed S, one heavy step at a time. Each finished step is skipped on a re-run.
#  1. CVAE with the 32 x 32 latent (configs/cvae_spatial32.yaml, 6,000 steps) and its decoder limit on <split>.
#     STOP=limit ends here (go / no-go: the limit must be well below the 16 x 16 one).
#  2. Decoder fine-tune (VGG16 3000 + PatchGAN 1.0 from step 500, 6,000 steps) and its limit.
#  3. Level-3 detail EBM (10,000 steps) given the level-2 image (6,000-step level-2 decoder), then three-level FID.
# usage: scripts/run_level3.sh <seed> <split> <w ...>     e.g. STOP=limit scripts/run_level3.sh 0 val
set -e
S=$1; SPLIT=$2; shift 2
PY=.venv/bin/python
R=artifacts/runs
N=cvae_spatial32_s$S
D=$(ls -d $R/$N-* 2>/dev/null || true)
if [ -n "$D" ] && [ ! -f "$D/checkpoint.pt" ]; then  # cut before the first checkpoint: nothing to continue
  mkdir -p artifacts/aborted; mv "$D" artifacts/aborted/; D=
fi
[ -f "$D/samples.png" ] || $PY -m facevae.cli train --config configs/cvae_spatial32.yaml \
  --set train.seed=$S --set name=$N ${D:+--resume $D/checkpoint.pt}
C=$(ls -d $R/$N-*)/checkpoint.pt
[ -s artifacts/eval/ceiling_${SPLIT}_$N.json ] || $PY scripts/decoder_ceiling.py $SPLIT $C > artifacts/eval/ceiling_${SPLIT}_$N.json
[ "$STOP" = limit ] && exit 0
F=decft_spatial32_s${S}_n6000_p3000_a1.0_s500
ls $R/$F-*/checkpoint.pt >/dev/null 2>&1 || $PY -m facevae.cli finetune-decoder $C --steps 6000 --weight 3000 \
  --adv-weight 1.0 --adv-start 500 --seed $S --name $F
DEC=$(ls -d $R/$F-*)/checkpoint.pt
[ -s artifacts/eval/ceiling_${SPLIT}_$F.json ] || $PY scripts/decoder_ceiling.py $SPLIT $DEC > artifacts/eval/ceiling_${SPLIT}_$F.json
[ "$STOP" = finetune ] && exit 0
L2=$(ls -d $R/decft_spatial_s${S}_n6000_p3000_a1.0_s500-*)/checkpoint.pt
E=level3_ebm_s${S}_n10000
ls $R/$E-*/flow.pt >/dev/null 2>&1 || $PY -m facevae.cli train-ms-ebm --config configs/cascade.yaml \
  --set cvae_checkpoint=$C --set base_checkpoint=$L2 --set kind=energy --set seed=$S --set name=$E \
  --set ckpt_every=100 --set resume=$(ls $R/$E-*/resume.pt 2>/dev/null || echo '""')
for W in "$@"; do
  $PY -m facevae.cli evaluate $DEC --classifier artifacts/classifier/classifier.pt --split $SPLIT \
    --ms-ebm $(ls -d $R/$E-*)/flow.pt --flow-steps 50 --guidance $W \
    --base-checkpoint $L2 --base-prior $(ls -d $R/cascade_ebm_s${S}_n10000-*)/flow.pt --base-guidance 2 \
    --root-checkpoint $(ls -d $R/decft_s${S}_n2000_p0-*)/checkpoint.pt --root-prior $(ls -d $R/ms_ebm_s$S-*)/flow.pt \
    --root-guidance 3 --out artifacts/eval/${SPLIT}_level3_s${S}_w$W.json
done
