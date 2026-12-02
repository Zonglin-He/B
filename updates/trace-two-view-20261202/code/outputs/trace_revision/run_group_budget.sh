#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
py=.venv/bin/python
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
grid="$("$py" "$out/group_budget.py" grid)"
while IFS= read -r point; do
  "$py" -u "$out/group_budget.py" run calibration "$point"
done <<< "$grid"
"$py" "$out/group_budget.py" select
grid="$("$py" "$out/group_budget.py" validation-grid)"
while IFS= read -r point; do
  "$py" -u "$out/group_budget.py" run validation "$point"
done <<< "$grid"
sensitivity="$("$py" "$out/group_budget.py" sensitivity)"
"$py" -u "$out/group_budget.py" run validation "$sensitivity"
"$py" "$out/group_budget.py" report
if [[ ! -s "$out/group_budget_audit.json" ]]; then
  "$py" -u "$out/audit_group_budget.py"
fi
for point in separate legacy grouped confidence; do
  "$py" -u "$out/group_budget_transfer.py" "$point"
done
"$py" "$out/group_budget_transfer.py" report
