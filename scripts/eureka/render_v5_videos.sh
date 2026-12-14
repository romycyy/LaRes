#!/usr/bin/env bash
# Render direction V5's post-verdict videos on the GPU box (IsaacGym env), one record_gif.py process per actor.
#   bash scripts/eureka/render_v5_videos.sh <study> [env indices...]
# study: r162 | r157 | r154. Output: logs/eureka_pen_spin/v5_videos/<study>/<actor>/<case>.mp4
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/isaacgym_env/bin:$PATH"
study="$1"; shift
envs=("${@:-0 1}")
M=config/eureka_pen_spin/manifests
P=logs/eureka_pen_spin/v5_pipeline_benchmark
Q=logs/eureka_pen_spin/v5_parent_search
R=logs/eureka_pen_spin/v5_trace_vs_numeric
case "$study" in
  r162) manifest=$M/eureka_pen_spin_v5_pipeline_video_s6232.yaml
        actors=("expert=expert" "hold=hold"
                "pair3_on=$P/pair3/repair_on/gen_0/candidates/gen0_cand1_a0/policy_source.py:$P/pair3/repair_on/gen_0/candidates/gen0_cand1_a0/selected_state.pt"
                "pair3_off=$P/pair3/repair_off/gen_0/candidates/gen0_cand0_a0/policy_source.py:$P/pair3/repair_off/gen_0/candidates/gen0_cand0_a0/selected_state.pt") ;;
  r157) manifest=$M/eureka_pen_spin_v5_parent_video_s6096.yaml
        actors=("hold=hold" "parent_L0_r2=$Q/L0/L0_r2.py:$Q/L0/L0_r2.state.pt" "L1_r2=$Q/L1/L1_r2.py:$Q/L1/L1_r2.state.pt") ;;
  r154) manifest=$M/eureka_pen_spin_v5_repair_video_s6059.yaml
        actors=("expert=expert" "parent=$Q/L0/L0_r2.py:$Q/L0/L0_r2.state.pt")
        for f in $(python3 -c "import json;d=json.load(open('$R/finalists.json'))['finalists'];print(' '.join(f'{k}={v[\"source_path\"]}:{v[\"state_path\"]}' for k,v in sorted(d.items())))"); do
          actors+=("$f"); done ;;
  *) echo "unknown study $study" >&2; exit 1 ;;
esac
for a in "${actors[@]}"; do
  name="${a%%=*}"; spec="${a#*=}"
  out=logs/eureka_pen_spin/v5_videos/$study/$name
  mkdir -p "$(dirname "$out")"; [ -f "$out/summary.json" ] && { echo "skip $name"; continue; }
  python -u scripts/eureka/record_gif.py --actor "$spec" --manifest "$manifest" --env-index ${envs[@]} --out-dir "$out" \
    > "$out.log" 2>&1 || { mkdir -p "$out"; echo "FAILED $name (see $out.log)"; }
  echo "done $name"
done
