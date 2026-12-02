"""Pooled IoU, group metrics, and paired episode intervals."""
from collections import Counter
import numpy as np


def mean_iou(counts):
    intersection, union = np.moveaxis(np.asarray(counts, dtype=float), -2, 0)
    ratios = np.divide(intersection, union, out=np.full_like(union, np.nan), where=union>0)
    return 100 * np.nanmean(ratios, axis=-1)


def summarize_cell(protocol, records):
    assert sum(len(r["images"]) for r in records) == protocol["images"]
    measured = records[2:] if len(records) > 3 else records
    n = sum(len(r["images"]) for r in measured)
    duration = sum(r["seconds"] for r in measured)
    transitions, group_n = Counter(), Counter()
    group_counts = {}
    group_errors = {}
    for row in records:
        transitions.update(row["transitions"])
        group_n.update(row["group_images"])
        for group, counts in row["groups"].items():
            group_counts[group] = group_counts.get(group, np.zeros_like(counts)) + counts
        for group, errors in row.get("group_errors", {}).items():
            group_errors.setdefault(group, Counter()).update(errors)
    pooled = np.sum([r["counts"] for r in records], axis=0)
    group_results = {}
    focus_classes = {"0":1,"1":1,"2":2,"3":2}
    for key, counts in group_counts.items():
        # Both the COCO-CD and Waterbirds vocabularies place foreground at labels 1 and 2.
        cls = focus_classes[key]
        fg_iou = 100*counts[0,cls]/counts[1,cls] if counts[1,cls] else None
        group_results[key] = dict(images=group_n[key], mIoU=float(mean_iou(counts)), fg_class=cls,
                                  fg_IoU=fg_iou, counts=counts.tolist())
        errors = group_errors.get(key, {})
        if errors.get("foreground", 0):
            group_results[key].update(
                identity_flip_pct=100*errors["identity_flip"]/errors["foreground"],
                foreground_miss_pct=100*errors["missing_foreground"]/errors["foreground"],
            )
    aggregate_groups = {}
    if group_counts:
        for name, group_ids in (("matched", ("0","3")), ("conflicting", ("1","2"))):
            keys = [g for g in group_ids if g in group_counts]
            if keys:
                counts = np.sum([group_counts[k] for k in keys], axis=0)
                aggregate_groups[name] = dict(images=sum(group_n[g] for g in keys), mIoU=float(mean_iou(counts)))
    result = dict(dataset=protocol["dataset"], backbone=protocol["backbone"], arm=protocol["arm"],
                  images=protocol["images"], episodes=len(records), mIoU=float(mean_iou(pooled)),
                  counts=pooled.tolist(), groups=group_results, context_groups=aggregate_groups,
                  measured_images=n, ms_per_image=1000*duration/n,
                  peak_mib=max(r["peak_mib"] for r in measured),
                  diagnostics_per_image=sum(r["diagnostics"] for r in measured)/n,
                  visual_inputs_per_image=sum(r["visual_inputs"] for r in measured)/n,
                  visual_calls_per_image=sum(r["visual_calls"] for r in measured)/n,
                  sham_eligible=sum(r["sham_eligible"] for r in records),
                  selected_candidates=sum(r["selected_candidates"] for r in records),
                  transitions=dict(transitions))
    if transitions["initial_correct"]:
        result["correct_to_wrong_pct"] = 100 * transitions["correct_to_wrong"]/transitions["initial_correct"]
    if transitions["initial_wrong"]:
        result["wrong_to_correct_pct"] = 100 * transitions["wrong_to_correct"]/transitions["initial_wrong"]
    return result
