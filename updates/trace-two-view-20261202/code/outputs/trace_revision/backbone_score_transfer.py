"""Select ViT-B/16 schedules on Waterbirds-Seg validation and audit score transfer."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import sys

import numpy as np

import waterbirds_score_controls as scores
from analyze import DRAWS, group_contrasts, interval, load_cell
from summarize import mean_iou
from tight_budget import csv_table
from weight_factor import FactorTRACE

OUT = Path(__file__).resolve().parent
RUNS = OUT / "backbone_score_study"
EVALUATE = scores.EVALUATE
BACKBONE = "ViT-B/16"
VAL_SEED = 20261202
ANCHOR = "s4_r3"
NATIVE_MLMP = "s10_r1"
FACTORS = ("class_only", "within_only")
ARMS = ("quality", "confidence", "mlmp")


@dataclass(frozen=True)
class Schedule:
    steps: int
    lr: float


TRACE_GRID = {f"s{s}_r{tag}": Schedule(s, lr) for s in (4, 8)
              for tag, lr in (("15", .0015), ("3", .003), ("6", .006), ("12", .012))}
MLMP_GRID = {f"s{s}_r{tag}": Schedule(s, lr) for s in (6, 10)
             for tag, lr in (("1", .001), ("2", .002), ("4", .004), ("8", .008))}


def grid(arm):
    return MLMP_GRID if arm == "mlmp" else TRACE_GRID


def result_path(phase, arm, name):
    native = "quality" if arm in FACTORS else arm
    return RUNS / f"{phase}_{arm}_{name}" / native / "result.json"


def validation_rows(root):
    with (root / "images/metadata.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "1"]
    rng = np.random.default_rng(VAL_SEED)
    chosen = []
    for category in ("0", "1", "2", "3"):
        group = sorted((r for r in rows if r["group_id"] == category), key=lambda r: r["img_filename"])
        assert len(group) == 74
        chosen.extend(group[i] for i in rng.choice(len(group), 72, replace=False))
    return sorted(chosen, key=lambda r: r["img_filename"])


def configure_factor(arm):
    build = EVALUATE.build_model
    EVALUATE.ControlledTRACE = FactorTRACE

    def build_factor(args, cfg, classes, roles):
        model, params = build(args, cfg, classes, roles)
        assert not cfg["class_extensions"]
        model.factor = arm
        model.factor_mapping = tuple(range(len(classes)))
        return model, dict(params, allocation_factor=arm)

    EVALUATE.build_model = build_factor


def run(phase, arm, name):
    trial = grid(arm)[name]
    native = "quality" if arm in FACTORS else arm
    sys.argv[:] = [sys.argv[0], f"{phase}_{arm}_{name}", "waterbirds_seg", native, "--backbone", BACKBONE,
                   "--batch-size", "16", "--steps", str(trial.steps), "--lr", str(trial.lr)]
    if arm in FACTORS:
        configure_factor(arm)
    if phase == "calibration":
        original = EVALUATE.setup_data

        def setup(args):
            cfg, ds, vocab, queries, roles, mapping, groups = original(args)
            root = Path(cfg["data_dir"])
            val = validation_rows(root)
            pairs = [(root / "images" / r["img_filename"],
                      root / "masks" / Path(r["img_filename"]).with_suffix(".png")) for r in val]
            assert all(im.is_file() and mask.is_file() for im, mask in pairs)
            assert not set(groups).intersection(str(im) for im, _ in pairs)
            ds.samples = pairs
            groups = {str(im): str(r["group_id"]) for (im, _), r in zip(pairs, val, strict=True)}
            assert len(groups) == len(ds) == 288
            return cfg, ds, vocab, queries, roles, mapping, groups

        EVALUATE.setup_data = setup
    EVALUATE.OUT = RUNS
    record_masks = phase == "test" and arm not in {"mlmp", "frozen"}
    EVALUATE.run(EVALUATE.parse_args(), episode_details=scores.details if record_masks else None)


def same_order(a, b):
    for field in ("dataset_config", "order_sha256", "vocabulary", "queries", "images"):
        assert a[0][field] == b[0][field]


def read(phase, arm, name):
    cell = load_cell(result_path(phase, arm, name))
    trial = grid(arm)[name]
    p, r, episodes, _ = cell
    method = p["method_config"]
    assert p["backbone"] == BACKBONE and p["dataset_config"]["batch_size"] == 16
    assert p["dataset"] == "waterbirds_seg" and p["images"] == (288 if phase == "calibration" else 2568)
    assert (method["steps"], method["lr"]) == (trial.steps, trial.lr)
    assert method["vision_outputs"] == list(range(-1, -13, -1))
    assert all(e["steps"] == (0 if arm == "frozen" else trial.steps) for e in episodes)
    assert {k: g["images"] for k, g in r["groups"].items()} == dict.fromkeys(("0", "1", "2", "3"), 72 if phase == "calibration" else 642)
    if arm != "mlmp":
        assert method["trace_max_regions"] == 7 and method["trace_reliability_mode"] == "two-view"
        assert method.get("allocation_factor") == (arm if arm in FACTORS else None)
    else:
        assert method["alpha_cls"] == 1.
    return cell


def row(arm, name, trial, observed):
    return dict(arm=arm, name=name, steps=trial.steps if arm != "frozen" else 0,
                lr=trial.lr if arm != "frozen" else None, images=observed["images"],
                mIoU=observed["mIoU"], ms=observed["ms_per_image"],
                worst=min(g["fg_IoU"] for g in observed["groups"].values()))


def select():
    reference = read("calibration", "quality", ANCHOR)
    trials, chosen = [], {}
    for arm in ARMS:
        rows = []
        for name, trial in grid(arm).items():
            cell = read("calibration", arm, name)
            same_order(cell, reference)
            rows.append(row(arm, name, trial, cell[1]))
        winner = max(rows, key=lambda r: (r["mIoU"], r["worst"], -r["steps"], -r["lr"]))
        chosen[arm] = winner["name"]
        trials.extend(rows)
    receipt = dict(seed=VAL_SEED, order=reference[0]["order_sha256"], trials=trials, chosen=chosen)
    path = RUNS / "selection.json"
    if path.is_file():
        assert json.loads(path.read_text()) == receipt
    else:
        EVALUATE.atomic_json(path, receipt)
    print(chosen, flush=True)
    return receipt


def test_cells(chosen):
    trace = [(arm, name) for name in dict.fromkeys((ANCHOR, chosen["quality"], chosen["confidence"]))
             for arm in ("quality", "confidence")]
    return [("frozen", ANCHOR)] + trace + [("mlmp", name) for name in dict.fromkeys((NATIVE_MLMP, chosen["mlmp"]))] + [
        (arm, chosen["quality"]) for arm in FACTORS]


def choose_worst(receipt):
    return {arm: max((r for r in receipt["trials"] if r["arm"] == arm),
                     key=lambda r: (r["worst"], r["mIoU"], -r["steps"], -r["lr"]))["name"]
            for arm in ARMS}


def compare(code, a, b):
    same_order(a, b)
    lo, hi = interval(a, b)
    worst, = [x for x in group_contrasts(a, b) if x["group"] == "worst"]
    return dict(contrast=code, left=a[1]["mIoU"], right=b[1]["mIoU"], delta=a[1]["mIoU"]-b[1]["mIoU"],
                lo=lo, hi=hi, worst_delta=worst["delta_quality_minus_arm_fg_iou"],
                worst_lo=worst["ci95_lower"], worst_hi=worst["ci95_upper"])


def backbone_interaction(bq, bp):
    lq, lp = (scores.read(16, arm) for arm in ("quality", "confidence"))
    same_order(bq, lq)
    same_order(bp, lp)
    n = len(bq[2])
    draws = np.random.default_rng(2701).multinomial(n, np.full(n, 1/n), DRAWS)
    cases = bq, bp, lq, lp
    resamples = [mean_iou((draws @ c[3].reshape(n, -1)).reshape(DRAWS, 2, -1)) for c in cases]
    lo, hi = np.quantile(resamples[0] - resamples[1] - resamples[2] + resamples[3], [.025, .975])
    a, b, c, d = (x[1]["mIoU"] for x in cases)
    return dict(b16=a-b, l14=c-d, difference=a-b-c+d, lo=lo.item(), hi=hi.item())


def report():
    receipt = select()
    chosen = receipt["chosen"]
    cases = {key: read("test", *key) for key in test_cells(chosen)}
    q = cases["quality", chosen["quality"]]
    p = cases["confidence", chosen["confidence"]]
    qa, pa = (cases[arm, ANCHOR] for arm in ("quality", "confidence"))
    contrasts = [("matched_native", qa, pa), ("independently_selected_scores", q, p),
                 ("matched_quality_schedule", q, cases["confidence", chosen["quality"]]),
                 ("matched_confidence_schedule", cases["quality", chosen["confidence"]], p),
                 ("frozen", q, cases["frozen", ANCHOR]),
                 ("selected_mlmp", q, cases["mlmp", chosen["mlmp"]]),
                 ("native_mlmp", qa, cases["mlmp", NATIVE_MLMP]),
                 ("within_fixed_quality_totals", q, cases["class_only", chosen["quality"]]),
                 ("within_fixed_confidence_totals", cases["within_only", chosen["quality"]], cases["confidence", chosen["quality"]]),
                 ("between_fixed_confidence_within", cases["class_only", chosen["quality"]], cases["confidence", chosen["quality"]])]
    worst = choose_worst(receipt)
    if all(result_path("test", a, k).is_file() for a, k in worst.items()):
        EVALUATE.atomic_json(RUNS / "worst_selection.json", worst)
        for a, k in worst.items():
            if (a, k) not in cases:
                cases[a, k] = read("test", a, k)
        wq, wp, wm = (cases[a, worst[a]] for a in ARMS)
        contrasts.extend((("worst_selected_scores", wq, wp), ("worst_selected_mlmp", wq, wm)))
    rows = [compare(*spec) for spec in contrasts]
    csv_table("backbone_score_waterbirds_calibration.csv", receipt["trials"])
    csv_table("backbone_score_waterbirds.csv", [row(a, k, grid(a)[k], c[1]) for (a, k), c in cases.items()])
    csv_table("backbone_score_waterbirds_contrasts.csv", rows)
    interaction = backbone_interaction(qa, pa)
    csv_table("backbone_score_waterbirds_interaction.csv", [interaction])
    for r in rows + [interaction]:
        print(r, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("grid", "run", "select", "test-grid", "worst-grid", "report"))
    parser.add_argument("phase", nargs="?", choices=("calibration", "test"))
    parser.add_argument("arm", nargs="?", choices=(*ARMS, *FACTORS, "frozen"))
    parser.add_argument("name", nargs="?")
    args = parser.parse_args()
    if args.operation == "grid":
        for i in range(8):
            for arm in ARMS:
                print(arm, tuple(grid(arm))[i])
    elif args.operation == "run":
        run(args.phase, args.arm, args.name)
    elif args.operation == "select":
        select()
    elif args.operation == "test-grid":
        chosen = json.loads((RUNS / "selection.json").read_text())["chosen"]
        for arm, name in test_cells(chosen):
            print(arm, name)
    elif args.operation == "worst-grid":
        receipt = json.loads((RUNS / "selection.json").read_text())
        for arm, name in choose_worst(receipt).items():
            if not result_path("test", arm, name).is_file():
                print(arm, name)
    else:
        report()
