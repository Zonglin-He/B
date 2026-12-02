#!/usr/bin/env bash
set -euo pipefail
project=/home/administ/TRACE
out="$project/outputs/paper_0728"
cd "$out/source"
export PYTHONPATH="$out/source" OMP_NUM_THREADS=2
python="$project/.venv/bin/python"
"$python" -c 'from pathlib import Path; import trace_ovss; assert Path(trace_ovss.__file__).resolve().is_relative_to(Path.cwd())'
for alias in "$@"; do
  "$python" -u -m trace_ovss.cli --dataset "$alias" --data-root "$project/data" --output "$out/released" --seed 0 --trials 3 --workers 2 > "$out/$alias.log" 2>&1
done
