#!/bin/sh
# Two-level latent model, seed S: vector EBM -> coarse image -> spatial latent -> image.
# usage: scripts/run_cascade.sh <seed> <split> <steps> <kind:w ...>   kind = flow | ebm, w = guidance of the fine level
# If a training was cut, run the same command again: it continues from resume.pt (saved every 100 steps).
# Sampler of the fine level (optional): SOLVER=euler|heun, FLOW_STEPS=<n> (default euler, 50; other values get a suffix).
set -e
S=$1; SPLIT=$2; STEPS=$3; shift 3
PY=.venv/bin/python
SOLVER=${SOLVER:-euler}; FS=${FLOW_STEPS:-50}
[ "$SOLVER$FS" = euler50 ] && SFX= || SFX=_${SOLVER}$FS
SFX=$SFX${TAG:+_$TAG}  # TAG: extra name for the result file
C=${SPATIAL:-$(ls -d artifacts/runs/cvae_spatial_s$S-*)/checkpoint.pt}  # SPATIAL: a fine-tuned decoder (same encoder)
B=$(ls -d artifacts/runs/decft_s${S}_n2000_p0-*)/checkpoint.pt
BP=$(ls -d artifacts/runs/ms_ebm_s$S-*)/flow.pt
for X in "$@"; do
  K=${X%%:*}; W=${X#*:}; N=cascade_${K}_s${S}_n$STEPS
  if [ "$K" = ebm ]; then KIND=energy; OPT=--ms-ebm; else KIND=velocity; OPT=--flow; fi
  ls artifacts/runs/$N-*/flow.pt >/dev/null 2>&1 || $PY -m facevae.cli train-ms-ebm --config configs/cascade.yaml \
    --set cvae_checkpoint=$C --set base_checkpoint=$B --set kind=$KIND --set seed=$S --set name=$N --set max_steps=$STEPS \
    --set ckpt_every=100 --set resume=$(ls artifacts/runs/$N-*/resume.pt 2>/dev/null || echo '""')
  $PY -m facevae.cli evaluate $C --classifier artifacts/classifier/classifier.pt --split $SPLIT $OPT $(ls artifacts/runs/$N-*/flow.pt) \
    --base-checkpoint $B --base-prior $BP --base-guidance 3 --flow-steps $FS --guidance $W --solver $SOLVER --out artifacts/eval/${SPLIT}_${N}_w$W$SFX.json
done
