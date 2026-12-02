#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
py=.venv/bin/python
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
for pair in 8:0.0005 8:0.001 8:0.002 10:0.0005 10:0.002; do
  steps="${pair%:*}"
  lr="${pair#*:}"
  "$py" -u "$out/budget_views.py" baseline reference pilot "pilot_mlmp_s${steps}_lr${lr/./p}" coco_object mlmp --steps "$steps" --lr "$lr"
done
"$py" "$out/tuned_mlmp.py"
decision="$out/latency_study/mlmp_pilot_selection.json"
id="$(jq -er '.choice.run' "$decision")"
if [[ "$id" != pilot_mlmp ]]; then
  steps="$(jq -er '.choice.steps' "$decision")"
  lr="$(jq -er '.choice.lr' "$decision")"
  "$py" -u "$out/budget_views.py" baseline reference holdout "${id/pilot_/holdout_}" coco_object mlmp --steps "$steps" --lr "$lr"
fi
"$py" "$out/tuned_mlmp.py" --holdout
