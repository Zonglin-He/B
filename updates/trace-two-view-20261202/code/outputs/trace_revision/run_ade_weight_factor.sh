#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
for factor in quality confidence class_only within_only equal_class; do
  .venv/bin/python -u "$out/weight_factor.py" "$factor" ade20k_fixed "ade20k_fixed_${factor}" ade20k quality --transitions
done
