#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2
out=outputs/trace_revision
exec 9>outputs/paper_0728/table1_gpu.lock
flock 9
if [[ ! -s "$out/ade_context_manifest.csv" || ! -s "$out/ade_context_manifest.json" ]]; then
  .venv/bin/python -u "$out/ade_context_manifest.py"
fi
for arm in quality confidence uniform mlmp; do
  .venv/bin/python -u "$out/ade_context_evaluate.py" fixed_l14 ade20k "$arm"
done
OPENBLAS_NUM_THREADS=2 .venv/bin/python "$out/analyze_ade_context.py"
