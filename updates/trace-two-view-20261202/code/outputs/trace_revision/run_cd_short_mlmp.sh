#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
py=.venv/bin/python
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
grid="$("$py" "$out/cd_short_mlmp.py" grid)"
while IFS= read -r trial; do
  "$py" -u "$out/cd_short_mlmp.py" run calibration "$trial"
done <<< "$grid"
selected="$("$py" "$out/cd_short_mlmp.py" select)"
"$py" -u "$out/cd_short_mlmp.py" run evaluation "$selected"
"$py" "$out/cd_short_mlmp.py" report
