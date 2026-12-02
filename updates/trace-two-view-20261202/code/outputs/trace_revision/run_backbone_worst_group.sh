#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
py=.venv/bin/python
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
while read -r arm config; do
  if [[ -n "$arm" ]]; then
    "$py" -u "$out/backbone_score_transfer.py" run test "$arm" "$config"
  fi
done <<< "$("$py" "$out/backbone_score_transfer.py" worst-grid)"
"$py" "$out/backbone_score_transfer.py" report
