#!/bin/sh
# Short CVAE pilots for the spatial latent + FID with real latents (the best any prior could do). Val only.
# usage: scripts/run_spatial_pilot.sh <steps> <grid:latent_dim:sigma ...>
set -e
PY=.venv/bin/python; N=$1; shift
for X in "$@"; do
  G=${X%%:*}; R=${X#*:}; D=${R%%:*}; S=${R#*:}; NAME=pilot_g${G}_d${D}_s${S}_n$N
  $PY -m facevae.cli train --config configs/cvae_spatial.yaml --set model.latent_grid=$G --set model.latent_dim=$D \
    --set loss.obs_std=$S --set train.max_steps=$N --set name=$NAME
  $PY scripts/decoder_ceiling.py val $(ls -d artifacts/runs/$NAME-*)/checkpoint.pt
done
