#!/usr/bin/env bash
set -uo pipefail
source /home/administ/TRACE/outputs/quality_only_supplement/queue.sh --definitions-only
cell audit_cd coco_cd quality --transitions --audit-candidates
cell mechanism_cd coco_cd plpd_exp --transitions

for arm in quality mlmp tent; do
  cell matched_cd coco_cd "$arm" --batch-size 4
done
for arm in quality mlmp tpt; do
  cell heldout_wb waterbirds_seg "$arm" --batch-size 2
done

for batch in 16 28; do
  for arm in quality mlmp; do
    cell "matched_cd_b${batch}" coco_cd "$arm" --batch-size "$batch"
  done
done
for arm in quality mlmp tent; do
  cell matched_cd_shuffle28 coco_cd "$arm" --batch-size 28 --episode-seed 20261202
done
for arm in quality mlmp tpt; do
  cell heldout_wb_b16 waterbirds_seg "$arm" --batch-size 16
done

for data in coco_cd voc21; do
  if [[ "$data" == coco_cd ]]; then
    tune=(--batch-size 4 --cohort cd_calibration)
    test=(--batch-size 4 --cohort cd_evaluation)
    trace_lr=(0.0086 0.0043 0.0172 0.0086)
    trace_steps=(5 5 5 3)
  else
    tune=(--batch-size 2 --cohort voc_train_calibration --sample-episodes 64)
    test=(--batch-size 2 --sample-episodes 128)
    trace_lr=(0.00063 0.000315 0.00126 0.00063)
    trace_steps=(36 36 36 18)
  fi
  for arm in quality mlmp; do
    if [[ "$arm" == quality ]]; then
      lr=(${trace_lr[@]})
      steps=(${trace_steps[@]})
    else
      lr=(0.001 0.0005 0.002 0.001)
      steps=(10 10 10 5)
    fi
    for slot in 0 1 2 3; do
      cell "tune_${data}_${slot}" "$data" "$arm" --backbone ViT-B/16 --lr "${lr[$slot]}" --steps "${steps[$slot]}" "${tune[@]}"
    done
    if values=$("$root/.venv/bin/python" "$out/choose_backbone.py" "$data" "$arm"); then
      read -r best_lr best_steps <<< "$values"
      cell "backbone_${data}" "$data" "$arm" --backbone ViT-B/16 --lr "$best_lr" --steps "$best_steps" "${test[@]}"
    else
      failures=$((failures + 1))
    fi
  done
done

for arm in quality uniform confidence target context plpd_exp sham three; do
  if [[ "$arm" == quality ]]; then
    cell mechanism_obj coco_object "$arm" --transitions --audit-candidates
  else
    cell mechanism_obj coco_object "$arm" --transitions
  fi
done
cell mechanism_obj coco_object mlmp
for arm in quality uniform confidence plpd_exp sham mlmp; do
  extra=()
  if [[ "$arm" != mlmp ]]; then extra=(--transitions); fi
  cell mechanism_voc21 voc21 "$arm" "${extra[@]}"
done
for dataset in voc20 pc59 pc60 coco_stuff; do
  cell "fair_${dataset}" "$dataset" quality
  cell "fair_${dataset}" "$dataset" mlmp
done

for arm in quality three mlmp; do
  cell budget_obj coco_object "$arm" --sample-episodes 36
done
cell budget_obj coco_object quality_small_k --sample-episodes 36 --steps 5
cell budget_obj_fast coco_object quality --sample-episodes 36 --steps 3 --max-regions 2
cell budget_obj_fast coco_object mlmp --sample-episodes 36

for data in coco_cd coco_object; do
  if [[ "$data" == coco_cd ]]; then
    batch=28
    samples=9
  else
    batch=14
    samples=18
  fi
  for arm in quality noise mask color; do
    extra=(--transitions)
    if [[ "$arm" == quality ]]; then extra+=(--audit-candidates); fi
    cell "perturb_${data}" "$data" "$arm" --batch-size "$batch" --sample-episodes "$samples" "${extra[@]}"
  done
  for cond in clean noise-1 noise-3 blur-1 blur-3 contrast-1 contrast-3; do
    extra=()
    if [[ "$cond" != clean ]]; then extra=(--corruption "$cond"); fi
    for arm in quality mlmp; do
      cell "stress_${data}_${cond}" "$data" "$arm" --batch-size "$batch" --sample-episodes "$samples" "${extra[@]}"
    done
  done
done
echo "$(date -Is) phase 2 complete failures=$failures"
exit "$failures"
