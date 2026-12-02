#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
py=.venv/bin/python
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
grid="$("$py" "$out/tight_budget.py" grid)"
while IFS= read -r point; do
  "$py" -u "$out/tight_budget.py" run calibration "$point"
done <<< "$grid"
"$py" "$out/tight_budget.py" select
grid="$("$py" "$out/tight_budget.py" validation-grid)"
while IFS= read -r point; do
  "$py" -u "$out/tight_budget.py" run validation "$point"
done <<< "$grid"
"$py" -u "$out/tight_budget.py" run validation conf_k24_area_matched
"$py" "$out/tight_budget.py" report
