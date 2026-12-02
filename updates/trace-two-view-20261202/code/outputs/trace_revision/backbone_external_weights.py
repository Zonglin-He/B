"""Check same-candidate score changes on the established ViT-B/16 transfer runs."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

import ade20k_transfer as ade
import backbone_score_transfer as backbone
import waterbirds_score_controls as scores
from analyze import group_contrasts, interval, load_cell
from tight_budget import csv_table

OUT = Path(__file__).resolve().parent
RUNS = OUT / "backbone_external_weight_study"
EVALUATE = backbone.EVALUATE
ANCHORS = {"coco_cd": OUT.parent / "quality_only_supplement/backbone_coco_cd",
           "ade20k": OUT / "transfer_study/ViT-B_16"}
SIZES = {"coco_cd": 256, "ade20k": 2000}
ARMS = ("quality", "confidence", *backbone.FACTORS)


def source(dataset, arm):
    return load_cell(ANCHORS[dataset] / arm / "result.json")


def run(dataset, arm):
    config = source(dataset, "quality")[0]["method_config"]
    native = "quality" if arm in backbone.FACTORS else arm
    sys.argv[:] = [sys.argv[0], arm, dataset, native, "--backbone", backbone.BACKBONE]
    if dataset == "coco_cd":
        sys.argv.extend(["--batch-size", "4", "--cohort", "cd_evaluation", "--steps", str(config["steps"]),
                         "--lr", str(config["lr"])])
    else:
        ade.configure()
    if arm in backbone.FACTORS:
        backbone.configure_factor(arm)
    EVALUATE.OUT = RUNS / dataset
    EVALUATE.run(EVALUATE.parse_args(), episode_details=scores.details)


def read(dataset, arm):
    native = "quality" if arm in backbone.FACTORS else arm
    return load_cell(RUNS / dataset / arm / native / "result.json")


def report():
    rows, contrasts, subgroups = [], [], []
    pairs = {"matched": ("quality", "confidence"), "mlmp": ("quality", "mlmp"),
             "within_fixed_quality_totals": ("quality", "class_only"),
             "within_fixed_confidence_totals": ("within_only", "confidence"),
             "between_fixed_confidence_within": ("class_only", "confidence")}
    for dataset, size in SIZES.items():
        anchor = source(dataset, "quality")
        cells = {arm: read(dataset, arm) for arm in ARMS}
        cells["mlmp"] = source(dataset, "mlmp")
        np.testing.assert_array_equal(cells["quality"][3], anchor[3])
        for arm, cell in cells.items():
            backbone.same_order(cell, anchor)
            assert cell[0]["backbone"] == backbone.BACKBONE and cell[0]["images"] == size
            params = cell[0]["method_config"].copy()
            if arm != "mlmp":
                assert params.pop("allocation_factor", None) == (arm if arm in backbone.FACTORS else None)
                assert params == anchor[0]["method_config"]
            rows.append(dict(dataset=dataset, arm=arm, images=size, mIoU=cell[1]["mIoU"], ms=cell[1]["ms_per_image"],
                             steps=params["steps"], lr=params["lr"]))
        for name, (a, b) in pairs.items():
            x, y = cells[a], cells[b]
            lo, hi = interval(x, y)
            contrasts.append(dict(dataset=dataset, contrast=name, delta=x[1]["mIoU"]-y[1]["mIoU"], lo=lo, hi=hi))
            subgroups.extend(dict(dataset=dataset, contrast=name, **r) for r in group_contrasts(x, y))
    csv_table("backbone_score_external.csv", rows)
    csv_table("backbone_score_external_contrasts.csv", contrasts)
    csv_table("backbone_score_external_groups.csv", subgroups)
    for r in contrasts:
        print(r, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("run", "report"))
    parser.add_argument("dataset", nargs="?", choices=ANCHORS)
    parser.add_argument("arm", nargs="?", choices=ARMS)
    args = parser.parse_args()
    if args.operation == "run":
        run(args.dataset, args.arm)
    else:
        report()
