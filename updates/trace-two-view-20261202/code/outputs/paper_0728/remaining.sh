#!/usr/bin/env bash
set -u
root=/home/administ/TRACE
out="$root/outputs/paper_0728"
cd "$root" || exit 1
export PYTHONPATH="$root/outputs/mlmp_comparison/compat" OMP_NUM_THREADS=2
while [[ ! -f "$out/july/coco_cd/summary.json" ]] && pgrep -f '[t]race_ovss.cli --dataset coco_cd ' >/dev/null; do sleep 10; done
if [[ ! -s "$out/released/waterbirds_seg/summary.json" ]]; then
    bash "$out/run_trace.sh" waterbirds_seg || echo 'FAILED released waterbirds_seg'
fi
for dataset in coco_cd waterbirds_seg; do
    for method in tent mlmp tpt watt clipartt; do
        echo "$(date -Is) $dataset $method started"
        if ! "$root/.venv/bin/python" -u "$out/lower_pillow_control.py" "$dataset" "$method" > "$out/${dataset}_${method}.log" 2>&1; then
            echo "$(date -Is) FAILED $dataset $method"
        fi
    done
done
