#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
for dataset in coco_cd coco_object; do
  .venv/bin/python -u outputs/trace_revision/oracle_regions.py "$dataset" "$dataset" quality --transitions
done
