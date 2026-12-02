#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
py=.venv/bin/python
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
for batch in 16 2; do
  for arm in quality confidence; do
    "$py" -u "$out/waterbirds_score_controls.py" run "$batch" "$arm"
  done
done
"$py" "$out/waterbirds_score_controls.py" report
for factor in class_only within_only; do
  "$py" -u "$out/waterbirds_score_controls.py" run 16 "$factor"
done
"$py" "$out/waterbirds_score_controls.py" report-factorial
