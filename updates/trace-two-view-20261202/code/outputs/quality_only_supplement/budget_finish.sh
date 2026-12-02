#!/usr/bin/env bash
set -uo pipefail
source /home/administ/TRACE/outputs/quality_only_supplement/queue.sh --definitions-only
# On the same 36 episodes, K=2/3 steps and K=8/5 steps bracketed 39 ms/image.
# Choose interpolation points from timing, and retain all accuracy outcomes.
for k in 3 4; do
  cell "budget_obj_k${k}_s4" coco_object quality --sample-episodes 36 --steps 4 --max-regions "$k"
done
echo "$(date -Is) budget completion failures=$failures"
exit "$failures"
