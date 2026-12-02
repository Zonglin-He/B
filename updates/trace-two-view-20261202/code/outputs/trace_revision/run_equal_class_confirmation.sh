#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2
out=outputs/trace_revision
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
.venv/bin/python -u "$out/weight_factor.py" equal_confidence mixed_both mixed_both_equal_confidence coco_cd quality --batch-size 4 --transitions
for pair in cd_sorted: cd_shuffled:271227; do
  cohort="${pair%:*}"
  seed="${pair#*:}"
  flags=()
  if [[ -n "$seed" ]]; then flags=(--episode-seed "$seed"); fi
  for factor in quality equal_class mean_class equal_confidence; do
    .venv/bin/python -u "$out/weight_factor.py" "$factor" "$cohort" "${cohort}_${factor}" coco_cd quality --batch-size 4 --transitions "${flags[@]}"
  done
done
.venv/bin/python -u outputs/quality_only_supplement/evaluate.py equal_class_cd_shuffle4_mlmp coco_cd mlmp --batch-size 4 --episode-seed 271227
.venv/bin/python -u "$out/weight_factor.py" equal_class wb_sorted wb_sorted_equal_class waterbirds_seg quality --batch-size 2 --transitions
