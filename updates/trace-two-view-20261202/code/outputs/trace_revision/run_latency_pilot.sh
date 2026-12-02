#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
run() {
  .venv/bin/python outputs/trace_revision/budget_views.py "$@"
}

run baseline reference pilot pilot_mlmp coco_object mlmp
run shared reference pilot pilot_shared_k8_s4 coco_object quality --max-regions 8 --steps 4
run exact packed pilot pilot_packed_exact_k8_s4 coco_object quality --max-regions 8 --steps 4

# Choose using pilot labels only. Change the update budget and region cap at fixed LR.
for pair in 4:6 8:4 8:5 8:6 12:4 16:4; do
  k="${pair%:*}"
  steps="${pair#*:}"
  run shared packed pilot "pilot_packed_k${k}_s${steps}" coco_object quality --max-regions "$k" --steps "$steps"
done
