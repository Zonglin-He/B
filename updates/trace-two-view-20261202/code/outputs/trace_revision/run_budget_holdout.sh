#!/usr/bin/env bash
set -euo pipefail
root=/home/administ/TRACE
out="$root/outputs/trace_revision"
cd "$root"
export OMP_NUM_THREADS=2
mkdir -p "$out/efficient_study"
exec 9>"$root/outputs/paper_0728/table1_gpu.lock"
flock 9
for mode in exact shared mlmp; do
  file="object_holdout_$mode"
  flags=(--heldout-coco-object)
  arm=quality
  view_mode="$mode"
  if [[ "$mode" == mlmp ]]; then
    view_mode=exact
    arm=mlmp
  else
    flags+=(--max-regions 8 --steps 4 --transitions)
  fi
  [[ -s "$out/efficient_study/$file/$arm/result.json" ]] && continue
  echo "$(date -Is) start $file"
  "$root/.venv/bin/python" -u "$out/shared_views.py" "$view_mode" "$file" coco_object "$arm" "${flags[@]}" > "$out/efficient_study/$file.log" 2>&1
  echo "$(date -Is) done $file"
done
echo "$(date -Is) complete"
