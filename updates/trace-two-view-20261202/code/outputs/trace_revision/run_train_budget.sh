#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
py=.venv/bin/python
test -s data/coco_budget_calibration/manifest.json
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
grid="$("$py" "$out/train_budget.py" grid)"
while IFS= read -r point; do
  "$py" -u "$out/train_budget.py" run calibration "$point"
done <<< "$grid"
"$py" "$out/train_budget.py" select
grid="$("$py" "$out/train_budget.py" validation-grid)"
while IFS= read -r point; do
  "$py" -u "$out/train_budget.py" run validation "$point"
done <<< "$grid"
"$py" "$out/train_budget.py" report
