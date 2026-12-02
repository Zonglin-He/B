#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
py=.venv/bin/python
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
grid="$("$py" "$out/backbone_score_transfer.py" grid)"
while read -r arm config; do
  "$py" -u "$out/backbone_score_transfer.py" run calibration "$arm" "$config"
done <<< "$grid"
"$py" "$out/backbone_score_transfer.py" select
grid="$("$py" "$out/backbone_score_transfer.py" test-grid)"
while read -r arm config; do
  "$py" -u "$out/backbone_score_transfer.py" run test "$arm" "$config"
done <<< "$grid"
"$py" "$out/backbone_score_transfer.py" report
