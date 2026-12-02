"""Transfer the training-selected group count to the fixed COCO-CD schedule."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys

from group_budget import FixedGroupsTRACE, RUNS, GRID
import budget_views as packed
from analyze import interval, load_cell

OUT = Path(__file__).resolve().parent
TRANSFER = RUNS / "transfer"
EVALUATE = packed.evaluate


def selected_groups():
    chosen = json.loads((RUNS / "selection.json").read_text())["chosen"]["two_view"]
    return next(groups for name, groups, *_ in GRID if name == chosen)


def run(mode):
    groups = {"grouped": selected_groups(), "legacy": -1, "separate": -1, "confidence": 0}
    sys.argv[:] = [sys.argv[0], mode, "coco_cd", "quality"]
    args = EVALUATE.parse_args()
    old_setup = EVALUATE.setup_data
    old_build = EVALUATE.build_model
    choices = {}

    def setup(*args):
        cfg, ds, labels, classes, roles, mapping, context_groups = old_setup(*args)
        assert len(ds) == 500 and cfg["trace_max_regions"] == 4 and cfg["batch_size"] == 28
        choices["canonical"] = mapping or tuple(range(len(classes)))
        return cfg, ds, labels, classes, roles, mapping, context_groups

    def build(*args):
        model, params = old_build(*args)
        model.group_count = groups[mode]
        model.class_weighting = "pooled"
        model.canonical = choices["canonical"]
        return model, dict(params, group_count=model.group_count, assignment=packed.assignment)

    packed.assignment = "exact" if mode == "separate" else "shared"
    EVALUATE.setup_data = setup
    EVALUATE.build_model = build
    EVALUATE.ControlledTRACE = FixedGroupsTRACE
    EVALUATE.OUT = TRANSFER
    EVALUATE.run(args)


def report():
    def read(mode):
        return load_cell(TRANSFER / mode / "quality/result.json")

    exact = read("separate")
    assert exact[1]["images"] == 500
    config = exact[0]["method_config"]
    rows = []
    for mode in ("separate", "legacy", "grouped", "confidence"):
        target = read(mode)
        for field in ("dataset_config", "order_sha256", "queries", "vocabulary"):
            assert target[0][field] == exact[0][field]
        for field in ("steps", "lr", "trace_max_regions", "vision_outputs"):
            assert target[0]["method_config"][field] == config[field]
        count = target[0]["method_config"]["group_count"]
        if count >= 0:
            assert all(e["diagnostics"] <= 2 * count * len(e["images"]) for e in target[2])
        assert [e["selected_candidates"] for e in target[2]] == [e["selected_candidates"] for e in exact[2]]
        metric = target[1]
        low, high = interval(target, exact)
        rows.append(dict(mode=mode, groups=count, steps=config["steps"], lr=config["lr"],
                         images=metric["images"], mIoU=metric["mIoU"], ms=metric["ms_per_image"],
                         probes=metric["diagnostics_per_image"], delta=metric["mIoU"] - exact[1]["mIoU"],
                         lo=low, hi=high))

    low, high = interval(read("grouped"), read("confidence"))
    rows[2]["delta_vs_confidence"] = rows[2]["mIoU"] - rows[3]["mIoU"]
    rows[2]["lo_vs_confidence"] = low
    rows[2]["hi_vs_confidence"] = high
    with (OUT / "group_budget_transfer.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[2]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("separate", "legacy", "grouped", "confidence", "report"))
    mode = parser.parse_args().mode
    if mode == "report":
        report()
    else:
        run(mode)
