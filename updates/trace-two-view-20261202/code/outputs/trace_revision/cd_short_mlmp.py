"""Select a short-budget MLMP schedule on separate COCO-CD episode blocks."""

from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

import class_mass_coverage as mass
import tight_budget as tight
from analyze import group_contrasts, interval, load_cell
from summarize import summarize_cell

OUT = Path(__file__).resolve().parent
RUNS = OUT / "cd_short_mlmp_study"
EVALUATE = tight.base.evaluate
SEED = 315021
TRAIN = tuple(sorted(np.random.default_rng(SEED).choice(17, size=6, replace=False).tolist()))
TEST = tuple(i for i in range(18) if i not in TRAIN)
GRID = {f"s{s}_r{tag}": (s, lr) for s in (5, 6, 7)
        for tag, lr in (("05", .0005), ("1", .001), ("2", .002), ("4", .004), ("8", .008))}


def result_path(phase, name):
    return RUNS / f"{phase}_{name}/mlmp/result.json"


def run(phase, name):
    steps, lr = GRID[name]
    sys.argv[:] = [sys.argv[0], f"{phase}_{name}", "coco_cd", "mlmp", "--steps", str(steps), "--lr", str(lr)]
    old = EVALUATE.episodes_for
    indices = TRAIN if phase == "calibration" else TEST

    def selected(args, ds, cfg):
        episodes = old(args, ds, cfg)
        assert len(ds) == 500 and len(episodes) == 18 and cfg["batch_size"] == 28
        return [episodes[i] for i in indices]

    EVALUATE.episodes_for = selected
    EVALUATE.OUT = RUNS
    EVALUATE.run(EVALUATE.parse_args())


def subset(cell, indices):
    protocol = cell[0].copy()
    episodes = [cell[2][i] for i in indices]
    images = [e["images"] for e in episodes]
    protocol["order_sha256"] = hashlib.sha256(json.dumps(images).encode()).hexdigest()
    protocol["images"] = sum(map(len, images))
    return protocol, summarize_cell(protocol, episodes), episodes, cell[3][list(indices)]


def compare_order(a, b):
    for key in ("order_sha256", "dataset_config", "vocabulary", "queries", "images"):
        assert a[0][key] == b[0][key]


def quota():
    return load_cell(mass.path("coco_cd", "quota_area_matched"))


def read(phase, name, reference):
    data = load_cell(result_path(phase, name))
    steps, lr = GRID[name]
    assert (data[0]["method_config"]["steps"], data[0]["method_config"]["lr"]) == (steps, lr)
    assert data[0]["method_config"]["alpha_cls"] == 1.0
    compare_order(data, reference)
    return data


def pick():
    reference = subset(quota(), TRAIN)
    assert reference[1]["images"] == 168
    cap = json.loads((tight.RUNS / "selection.json").read_text())["cap"]
    rows = []
    for name, (steps, lr) in GRID.items():
        r = read("calibration", name, reference)[1]
        rows.append(dict(name=name, steps=steps, lr=lr, mIoU=r["mIoU"], ms=r["ms_per_image"]))
    best = max((r for r in rows if r["ms"] <= cap), key=lambda r: (r["mIoU"], -r["ms"]))
    receipt = dict(seed=SEED, calibration=list(TRAIN), evaluation=list(TEST), cap=cap, trials=rows, chosen=best["name"])
    path = RUNS / "selection.json"
    if path.is_file():
        assert json.loads(path.read_text()) == receipt
    else:
        EVALUATE.atomic_json(path, receipt)
    print(best["name"], flush=True)
    return receipt


def report():
    receipt = pick()
    q = subset(quota(), TEST)
    assert q[1]["images"] == 332
    short = read("evaluation", receipt["chosen"], q)
    native = load_cell(OUT.parent / "quality_only_supplement/matched_cd_b28/mlmp/result.json")
    rows = []
    for name, baseline in (("selected_short", short), ("native", subset(native, TEST))):
        compare_order(q, baseline)
        lo, hi = interval(q, baseline)
        worst, = [row for row in group_contrasts(q, baseline) if row["group"] == "worst"]
        rows.append(dict(baseline=name, images=332, mlmp_mIoU=baseline[1]["mIoU"], mlmp_ms=baseline[1]["ms_per_image"],
                         trace_mIoU=q[1]["mIoU"], trace_ms=q[1]["ms_per_image"],
                         delta=q[1]["mIoU"]-baseline[1]["mIoU"], lo=lo, hi=hi,
                         worst_fg_delta=worst["delta_quality_minus_arm_fg_iou"],
                         worst_fg_lo=worst["ci95_lower"], worst_fg_hi=worst["ci95_upper"]))
    tight.csv_table("cd_short_mlmp_calibration.csv", receipt["trials"])
    tight.csv_table("cd_short_mlmp_validation.csv", rows)
    for row in rows:
        print(row, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("grid", "run", "select", "report"))
    parser.add_argument("phase", nargs="?", choices=("calibration", "evaluation"))
    parser.add_argument("name", nargs="?", choices=GRID)
    args = parser.parse_args()
    if args.operation == "grid":
        print(*GRID, sep="\n")
    elif args.operation == "run":
        run(args.phase, args.name)
    elif args.operation == "select":
        pick()
    else:
        report()
