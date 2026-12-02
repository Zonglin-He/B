#!/usr/bin/env bash
set -euo pipefail
root=/home/administ/TRACE
out="$root/outputs/trace_revision"
src="$root/outputs/quality_only_supplement"
cd "$root"
export OMP_NUM_THREADS=2
exec 9>"$root/outputs/paper_0728/table1_gpu.lock"
flock 9
mapping=(voc20:fair_voc20 voc21:mechanism_voc21 pc59:fair_pc59 pc60:fair_pc60
         coco_object:mechanism_obj coco_stuff:fair_coco_stuff coco_cd:matched_cd_b28
         waterbirds_seg:heldout_wb_b16)
for pair in "${mapping[@]}"; do
  data="${pair%%:*}"
  suite="${pair##*:}"
  [[ -s "$src/$suite/frozen/result.json" ]] && continue
  echo "$(date -Is) start $suite"
  "$root/.venv/bin/python" -u "$src/evaluate.py" "$suite" "$data" frozen >"$out/frozen_${data}.log" 2>&1
  echo "$(date -Is) done $suite"
done
echo "$(date -Is) complete"
