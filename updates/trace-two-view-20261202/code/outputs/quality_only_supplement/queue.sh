#!/usr/bin/env bash
set -uo pipefail
root=/home/administ/TRACE
out="$root/outputs/quality_only_supplement"
cd "$root" || exit 1
export OMP_NUM_THREADS=2
exec 9>"$root/outputs/paper_0728/table1_gpu.lock"
flock 9
failures=0
cell() {
  local suite="$1" data="$2" arm="$3"
  shift 3
  if [[ -s "$out/$suite/$arm/result.json" ]]; then
    return
  fi
  echo "$(date -Is) start $suite $arm"
  if "$root/.venv/bin/python" -u "$out/evaluate.py" "$suite" "$data" "$arm" "$@" > "$out/${suite}__${arm}.log" 2>&1; then
    echo "$(date -Is) done $suite $arm"
  else
    echo "$(date -Is) FAILED $suite $arm"
    failures=$((failures + 1))
  fi
}
if [[ "${1:-}" == --definitions-only ]]; then return; fi
for arm in quality uniform confidence target context plpd sham three quality_small_k; do
  cell mechanism_cd coco_cd "$arm" --transitions
done
for arm in noise mask color; do
  cell mechanism_cd coco_cd "$arm" --transitions
done
for arm in quality mlmp tent; do
  cell matched_cd coco_cd "$arm" --batch-size 4
done
for arm in quality mlmp tpt; do
  cell heldout_wb waterbirds_seg "$arm" --batch-size 2
done
for arm in quality mlmp; do
  cell vitb_cd coco_cd "$arm" --batch-size 4 --backbone ViT-B/16
done
echo "$(date -Is) phase 1 complete failures=$failures"
exit "$failures"
