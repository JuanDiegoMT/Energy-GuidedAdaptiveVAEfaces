#!/bin/sh
# Stage 6, TEST split, frozen protocol (docs/evaluation_protocol.md). EBM steps = 300 (chosen on val).
set -e
CLF=artifacts/classifier/classifier.pt
ck() { echo $(ls -d artifacts/runs/$1-2*)/checkpoint.pt; }
ev() { .venv/bin/python -m facevae.cli evaluate "$@" --classifier $CLF --split test; }
for m in beta1_vae beta2_vae beta4_vae cvae cvae_routed cvae_wide cvae_dropout; do
  ev $(ck $m) --out artifacts/eval/test_$m.json
done
ev $(ck cvae) --energy $(ls -d artifacts/runs/ebm-*)/energy.pt --langevin-steps 300 --out artifacts/eval/test_cvae_ebm300.json
