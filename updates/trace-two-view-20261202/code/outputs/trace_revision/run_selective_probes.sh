#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
out=outputs/trace_revision
py=.venv/bin/python
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
for steps in 4 5; do
  for rate in 6 9 14 20; do
    "$py" -u "$out/selective_probes.py" run calibration "s${steps}_r${rate}" sparse
  done
done
chosen="$("$py" "$out/selective_probes.py" select)"
for mode in sparse union confidence two_groups refresh_sparse refresh_union; do
  "$py" -u "$out/selective_probes.py" run cd - "$mode"
done
for mode in sparse union confidence two_groups; do
  "$py" -u "$out/selective_probes.py" run validation "$chosen" "$mode"
done
if [[ "$chosen" != s4_r9 ]]; then
  for mode in sparse confidence; do
    "$py" -u "$out/selective_probes.py" run validation s4_r9 "$mode"
  done
fi
for rate in 20 28; do
  "$py" -u "$out/selective_probes.py" run-mlmp calibration "mlmp_s5_r${rate}"
done
"$py" -u "$out/selective_probes.py" run-mlmp validation
"$py" -u "$out/selective_probes.py" report
