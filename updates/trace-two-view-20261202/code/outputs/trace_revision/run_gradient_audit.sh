#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
for dataset in coco_cd coco_object ade20k; do
  result="$out/gradient_audit_study/$dataset/episodes.jsonl"
  [[ -s "$result" ]] || .venv/bin/python -u "$out/gradient_audit.py" "$dataset"
done
