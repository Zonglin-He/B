#!/usr/bin/env bash
set -euo pipefail
out=/home/administ/TRACE/outputs/trace_revision
root=/home/administ/TRACE
cd "$root"
export OMP_NUM_THREADS=2
mkdir -p "$out/batch_study"
exec 9>"$root/outputs/paper_0728/table1_gpu.lock"
flock 9
for dataset in coco_cd waterbirds_seg; do
  if [[ "$dataset" == coco_cd ]]; then batches=(4 16 28); else batches=(2 16); fi
  for batch in "${batches[@]}"; do
    for mode in pooled per_image; do
      suite="${dataset}_b${batch}_${mode}"
      [[ -s "$out/batch_study/$suite/quality/result.json" ]] && continue
      echo "$(date -Is) start $suite"
      "$root/.venv/bin/python" -u "$out/image_normalization.py" "$mode" "$suite" "$dataset" quality --batch-size "$batch" --episode-seed 271227 >"$out/batch_study/$suite.log" 2>&1
      echo "$(date -Is) done $suite"
    done
  done
done
echo "$(date -Is) complete"
