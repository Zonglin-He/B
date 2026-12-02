#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
for dataset in coco_cd coco_object; do
  flags=()
  if [[ "$dataset" == coco_object ]]; then flags=(--sample-episodes 36); fi
  for mode in near far; do
    .venv/bin/python -u "$out/context_energy.py" "$mode" "${dataset}_${mode}" "$dataset" quality --transitions "${flags[@]}"
  done
done
