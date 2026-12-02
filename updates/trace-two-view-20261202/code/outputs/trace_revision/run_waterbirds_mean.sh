#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
.venv/bin/python -u "$out/weight_factor.py" mean_class wb_sorted wb_sorted_mean_class waterbirds_seg quality --batch-size 2 --transitions
.venv/bin/python -u "$out/weight_factor.py" mean_class wb_sorted_b16 wb_sorted_b16_mean_class waterbirds_seg quality --batch-size 16 --transitions
