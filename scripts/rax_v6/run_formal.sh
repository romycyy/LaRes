#!/bin/bash
# Run from LaRes after the three verified bundles and freeze.json have been archived.
set -euo pipefail
source ~/isaacgym_env/bin/activate
export PYTHONPATH="$HOME/rax-v6-host:$PWD"
out=logs/eureka_pen_spin/v7_formal
cmp docs/reports/v7/rax/freeze.json "$out/freeze.json"
for j in 1 2 3; do
  for seed in 7100 7101 7102 7103; do
    name="session${j}_s${seed}"
    if test -f "$out/$name/summary.json"; then continue; fi
    python scripts/rax_v6/formal.py "$j" "$seed"
  done
done
for j in 1 2 3; do
  if test -f "$out/videos/session$j/summary.json"; then continue; fi
  python scripts/eureka/record_gif.py --actor "replay:$out/session${j}_s7100/trace.npz" \
    --manifest logs/eureka_pen_spin/v6_rank/eureka_pen_spin_v6_confirmation_s7100.yaml \
    --env-index 0 --out-dir "$out/videos/session$j"
done
