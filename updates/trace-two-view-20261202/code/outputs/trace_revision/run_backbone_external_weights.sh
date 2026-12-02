#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
py=.venv/bin/python
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
for dataset in coco_cd ade20k; do
  for arm in quality confidence class_only within_only; do
    "$py" -u "$out/backbone_external_weights.py" run "$dataset" "$arm"
  done
done
"$py" "$out/backbone_external_weights.py" report
