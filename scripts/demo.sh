#!/bin/sh
# Demo with the saved seed-0 models. usage: scripts/demo.sh [seed]   (another seed = other faces)
# NO_OPEN=1 only writes the PNGs to artifacts/demo/ and does not open them.
set -e
cd "$(dirname "$0")/.."
R=artifacts/runs
FACEVAE_THREADS=${FACEVAE_THREADS:-3} OMP_NUM_THREADS=${FACEVAE_THREADS:-3} .venv/bin/python scripts/demo.py \
  $R/cvae_spatial_s0-*/checkpoint.pt $R/cascade_flow_s0_n5000-*/flow.pt \
  $R/decft_s0_n2000_p0-*/checkpoint.pt $R/ms_ebm_s0-*/flow.pt --seed "${1:-0}"
[ -n "$NO_OPEN" ] || for f in artifacts/demo/*.png; do xdg-open "$f" >/dev/null 2>&1 & done
echo "Listo. Otras caras: scripts/demo.sh 7"
