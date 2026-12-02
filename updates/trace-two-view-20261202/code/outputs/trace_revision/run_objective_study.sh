#!/usr/bin/env bash
set -euo pipefail
root=/home/administ/TRACE
out="$root/outputs/trace_revision"
cd "$root"
export OMP_NUM_THREADS=2
mkdir -p "$out/objective_study"
exec 9>"$root/outputs/paper_0728/table1_gpu.lock"
flock 9
for dataset in coco_cd coco_object; do
  flags=()
  if [[ "$dataset" == coco_object ]]; then flags=(--sample-episodes 36); fi
  for mode in dense region; do
    for cls in 0 1; do
      suite="${dataset}_${mode}_cls${cls}"
      [[ -s "$out/objective_study/$suite/quality/result.json" ]] && continue
      echo "$(date -Is) start $suite"
      "$root/.venv/bin/python" -u "$out/objective_factorial.py" "$mode" "$cls" "$suite" "$dataset" quality "${flags[@]}" > "$out/objective_study/$suite.log" 2>&1
      echo "$(date -Is) done $suite"
    done
  done
done
echo "$(date -Is) complete"
