#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
py=.venv/bin/python
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9

"$py" "$out/analyze_latency.py"
"$py" "$out/validate_budget_views.py"
decision="$out/latency_study/pilot_selection.json"
if ! jq -e '.chosen != null' "$decision" >/dev/null; then
  printf 'No calibrated setting satisfies the pilot budget.\n'
  exit 0
fi

run() {
  "$py" -u "$out/budget_views.py" "$@"
}
run baseline reference holdout holdout_mlmp coco_object mlmp
run shared packed holdout holdout_packed_k8_s4 coco_object quality --max-regions 8 --steps 4
k="$(jq -er '.chosen.k' "$decision")"
steps="$(jq -er '.chosen.steps' "$decision")"
if [[ "$k:$steps" != 8:4 ]]; then
  run shared packed holdout "holdout_packed_k${k}_s${steps}" coco_object quality --max-regions "$k" --steps "$steps"
fi
"$py" "$out/analyze_latency.py" --holdout
