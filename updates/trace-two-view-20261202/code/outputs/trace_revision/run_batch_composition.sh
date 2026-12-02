#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
arms=(quality mlmp frozen)
for order in homogeneous mixed_class mixed_scene mixed_both large_mixed; do
  batch=4
  if [[ "$order" == large_mixed ]]; then batch=16; fi
  for method in "${arms[@]}"; do
    .venv/bin/python -u outputs/trace_revision/batch_composition.py "$order" "$order" coco_cd "$method" --batch-size "$batch"
  done
done
