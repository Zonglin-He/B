#!/usr/bin/env bash
set -euo pipefail
dir="$(cd "$(dirname "$0")" && pwd)"
cd "$dir"
"$dir/../../.venv/bin/python" make_tables.py
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" candidate_separation.py summarize
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" candidate_separation.py summarize-pc60
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" finalization_tables.py
if [[ -d batch_study ]]; then
  OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" analyze_batch.py
fi
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" analyze_context.py
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" analyze_new_benchmarks.py
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" analyze_efficient.py
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" analyze_latency.py --holdout
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" tuned_mlmp.py --holdout
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" analyze_composition.py
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" analyze_ade_context.py
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" analyze_oracle.py
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" analyze_gradient_audit.py
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" analyze_weight_factor.py
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" analyze_equal_class.py
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" analyze_budget_equal_class.py
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" train_budget.py report
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" group_budget.py report
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" group_budget_transfer.py report
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" tight_budget.py report
for dataset in coco_cd ade20k; do
  OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" coverage_transfer.py "$dataset" report
done
for dataset in coco_cd coco_object ade20k; do
  OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" class_mass_coverage.py "$dataset" report
done
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" waterbirds_score_controls.py report
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" waterbirds_score_controls.py report-factorial
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" cd_short_mlmp.py report
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" backbone_score_transfer.py report
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" backbone_external_weights.py report
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" selective_probes.py report
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" analyze_waterbirds_mean.py
OPENBLAS_NUM_THREADS=2 "$dir/../../.venv/bin/python" analyze_context_energy.py
"$dir/../../.venv/bin/python" make_round_tables.py location objective transfer sharing latency composition ade_context oracle gradient_audit weight_factor equal_class_confirmation training_budget group_budget context_energy tight_budget class_mass_coverage waterbirds_score backbone_score selective_probes
mkdir -p build
tools/tectonic --keep-logs --outdir build main.tex
