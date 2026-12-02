#!/usr/bin/env bash
set -euo pipefail
root=/home/administ/TRACE
out="$root/outputs/trace_revision"
cd "$root"
export OMP_NUM_THREADS=2
mkdir -p "$out/transfer_study"
[[ -s "$root/data/ade20k/archive.sha256" ]]
exec 9>"$root/outputs/paper_0728/table1_gpu.lock"
flock 9
for backbone in ViT-L/14 ViT-B/16; do
  if [[ "$backbone" == ViT-L/14 ]]; then modes=(quality mlmp uniform confidence); else modes=(quality mlmp); fi
  label="${backbone//\//_}"
  for mode in "${modes[@]}"; do
    [[ -s "$out/transfer_study/$label/$mode/result.json" ]] && continue
    echo "$(date -Is) start $label $mode"
    "$root/.venv/bin/python" -u "$out/ade20k_transfer.py" "$label" ade20k "$mode" --backbone "$backbone" >"$out/transfer_study/${label}_$mode.log" 2>&1
    echo "$(date -Is) done $label $mode"
  done
done
echo "$(date -Is) complete"
