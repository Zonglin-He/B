#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2
out=outputs/trace_revision
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
.venv/bin/python -u "$out/weight_factor.py" mean_class mixed_both mixed_both_mean_class coco_cd quality --batch-size 4 --transitions
.venv/bin/python -u "$out/weight_factor.py" mean_class large_mixed large_mixed_mean_class coco_cd quality --batch-size 16 --transitions
