#!/usr/bin/env bash
set -euo pipefail
root=/home/administ/TRACE
out="$root/outputs/trace_revision"
cd "$root"
export OMP_NUM_THREADS=2
mkdir -p "$out/efficient_study"
exec 9>"$root/outputs/paper_0728/table1_gpu.lock"
flock 9
for k in 8 16; do
  for mode in exact shared; do
    suite="object_k${k}_${mode}"
    [[ -s "$out/efficient_study/$suite/quality/result.json" ]] && continue
    echo "$(date -Is) start $suite"
    "$root/.venv/bin/python" -u "$out/shared_views.py" "$mode" "$suite" coco_object quality --sample-episodes 36 --steps 4 --max-regions "$k" --transitions > "$out/efficient_study/$suite.log" 2>&1
    echo "$(date -Is) done $suite"
  done
done
for mode in exact shared; do
  suite="cd_${mode}"
  [[ -s "$out/efficient_study/$suite/quality/result.json" ]] && continue
  echo "$(date -Is) start $suite"
  "$root/.venv/bin/python" -u "$out/shared_views.py" "$mode" "$suite" coco_cd quality --transitions > "$out/efficient_study/$suite.log" 2>&1
  echo "$(date -Is) done $suite"
done
echo "$(date -Is) complete"
