#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=outputs/trace_revision
py=.venv/bin/python
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
for dataset in "$@"; do
  for mode in clean all all_matched quota_area quota_area_matched quota_area_confidence; do
    folder="$mode"
    if [[ "$dataset" == coco_object ]]; then
      folder="validation_$mode"
    fi
    if [[ -f "$out/class_mass_coverage_study/$dataset/$folder/quality/result.json" ]]; then
      continue
    fi
    "$py" -u "$out/class_mass_coverage.py" "$dataset" "$mode"
  done
  if [[ "$dataset" == coco_cd ]]; then
    "$py" -u "$out/class_mass_coverage.py" "$dataset" mlmp-transfer
  fi
  "$py" "$out/class_mass_coverage.py" "$dataset" report
done
