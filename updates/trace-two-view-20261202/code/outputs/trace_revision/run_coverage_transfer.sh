#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
py=.venv/bin/python
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
for dataset in "$@"; do
  for strategy in reference clean quality quality_conf all area; do
    "$py" -u "$out/coverage_transfer.py" "$dataset" "$strategy"
  done
  "$py" "$out/coverage_transfer.py" "$dataset" report
done
