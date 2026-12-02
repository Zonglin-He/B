#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
for cohort in mixed_both large_mixed; do
  batch=4
  if [[ "$cohort" == large_mixed ]]; then batch=16; fi
  for factor in quality confidence class_only within_only equal_class; do
    .venv/bin/python -u "$out/weight_factor.py" "$factor" "$cohort" "${cohort}_${factor}" coco_cd quality --batch-size "$batch" --transitions
  done
done
