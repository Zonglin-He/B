"""Select both operating points on train2017 under a shared latency cap."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np

import budget_views as packed
from prepare_coco_budget_data import TARGET

evaluate = packed.evaluate
OUT = Path(__file__).resolve().parent
RUNS = OUT / "train_budget_study"
DESIGN = {
    "mlmp": [(f"mlmp_s{s}_{r}", s, lr, None, "none")
             for s in (10, 8) for r, lr in (("r1", .001), ("r2", .002), ("r3", .003), ("r4", .004))],
    "trace": [
        ("trace_k12_s4_r2", 4, .002, 12, "pooled"),
        ("trace_k12_s4_r3", 4, .003, 12, "pooled"),
        ("trace_k12_s4_r45", 4, .0045, 12, "pooled"),
        ("trace_k12_s4_r6", 4, .006, 12, "pooled"),
        ("trace_k8_s5_r3", 5, .003, 8, "pooled"),
        ("trace_k8_s5_r45", 5, .0045, 8, "pooled"),
        ("trace_k12_s4_mean_r3", 4, .003, 12, "mean_class"),
        ("trace_k12_s4_mean_r45", 4, .0045, 12, "mean_class"),
    ],
}
CAP = 1.05
NATIVE = "mlmp_s10_r1"
TRACE_REFERENCE = "trace_k12_s4_r3"


class CalibratedTRACE(packed.PackedTRACE):
    def evaluate_trace_views(self, images, probabilities, candidates):
        rows = super().evaluate_trace_views(images, probabilities, candidates)
        if self.class_weighting == "pooled":
            return rows
        labels = np.array([self.canonical[row["class_idx"]] for row in rows])
        counts = np.bincount(labels)
        return [dict(row, reliability=row["reliability"] / int(counts[label]))
                for row, label in zip(rows, labels, strict=True)]


def run(phase, cell, *, output=RUNS, trace_class=CalibratedTRACE, trace_options=None, episode_details=None):
    name, steps, lr, k, allocation = cell
    mlmp = name.startswith("mlmp")
    arguments = ["evaluate.py", f"{phase}_{name}", "coco_object", "mlmp" if mlmp else "quality",
                 "--steps", str(steps), "--lr", str(lr)]
    if k is not None:
        arguments += ["--max-regions", str(k)]
    sys.argv[:] = arguments
    args = evaluate.parse_args()
    raw_setup, raw_build = evaluate.setup_data, evaluate.build_model
    record = TARGET / "manifest.json"
    manifest = json.loads(record.read_text())
    dataset_hash = hashlib.sha256(record.read_bytes()).hexdigest()
    spec = {}

    def setup(args):
        config, dataset, vocab, queries, roles, mapping, groups = raw_setup(args)
        assert len(vocab) == 81 and mapping is not None and config["batch_size"] == 14
        spec["canonical"] = tuple(mapping)
        if phase == "calibration":
            dataset.samples = [(TARGET / "images/train2017" / row["image"],
                                TARGET / "annotations/train2017" / row["mask"])
                               for row in manifest["pairs"]]
            assert len(dataset.samples) == 560
            config = dict(config, data_dir=TARGET)
        return config, dataset, vocab, queries, roles, mapping, groups

    def build(args, config, classes, roles):
        model, parameters = raw_build(args, config, classes, roles)
        if not mlmp:
            model.class_weighting = allocation
            model.canonical = spec["canonical"]
            for key, value in (trace_options or {}).items():
                setattr(model, key, value)
        return model, dict(parameters, phase=phase, allocation=allocation,
                           settings_id=name, training_manifest_sha256=dataset_hash,
                           implementation="upstream" if mlmp else "packed_shared",
                           **(trace_options or {}))

    packed.assignment = "shared"
    evaluate.OUT = output
    evaluate.setup_data = setup
    evaluate.build_model = build
    evaluate.ControlledTRACE = trace_class
    evaluate.run(args, episode_details=episode_details)


def cell_by_name(name):
    return next(cell for grid in DESIGN.values() for cell in grid if cell[0] == name)


def result_path(phase, name):
    arm = "mlmp" if name.startswith("mlmp") else "quality"
    return RUNS / f"{phase}_{name}" / arm / "result.json"


def observation(phase, cell, baseline):
    from analyze import load_cell, interval
    name, steps, lr, k, allocation = cell
    row = load_cell(result_path(phase, name))
    protocol, result, episodes, _ = row
    config = protocol["method_config"]
    assert config["settings_id"] == name and config["phase"] == phase
    assert config["steps"] == steps and config["lr"] == lr and config.get("trace_max_regions") == k
    assert all(e["steps"] == steps for e in episodes)
    assert config["allocation"] == allocation and config["training_manifest_sha256"] == (
        hashlib.sha256((TARGET / "manifest.json").read_bytes()).hexdigest())
    for field in ("dataset_config", "order_sha256", "queries", "vocabulary"):
        assert protocol[field] == baseline[0][field]
    expected = 560 if phase == "calibration" else 5000
    assert result["images"] == expected
    assert protocol["dataset_config"]["batch_size"] == 14
    lo, hi = interval(row, baseline)
    return dict(phase=phase, setting=name, steps=steps, lr=lr, region_cap=k, allocation=allocation,
                images=expected, mIoU=result["mIoU"], ms=result["ms_per_image"], p95=float(np.quantile(
                    [1000 * e["seconds"] / len(e["images"]) for e in episodes[2:]], .95)),
                peak_mib=result["peak_mib"], reference=baseline[0]["method_config"]["settings_id"],
                delta=result["mIoU"] - baseline[1]["mIoU"], lo=lo, hi=hi)


def choose():
    from analyze import load_cell
    baseline = load_cell(result_path("calibration", NATIVE))
    native_ms = baseline[1]["ms_per_image"]
    observed = {}
    selected = {}
    for method, grid in DESIGN.items():
        assert len(grid) == 8
        observations = [observation("calibration", cell, baseline) for cell in grid]
        eligible = [row for row in observations if row["ms"] <= CAP * native_ms]
        assert eligible, f"No eligible operating point for {method}"
        observed[method] = observations
        selected[method] = max(eligible, key=lambda row: (row["mIoU"], -row["ms"]))["setting"]
    receipt = dict(rule="highest calibration mIoU subject to measured mean latency, lower latency breaks ties",
                   reference=NATIVE, latency_cap=CAP * native_ms, latency_ratio=CAP,
                   designs=observed, chosen=selected)
    location = RUNS / "selection.json"
    if location.is_file():
        assert json.loads(location.read_text()) == json.loads(json.dumps(receipt))
    else:
        evaluate.atomic_json(location, receipt)
    print(f"COCO train2017 latency cap {CAP * native_ms:.3f} ms. Selected {selected}.", flush=True)
    return receipt


def calibration_stability(receipt):
    """Estimate selection stability over calibration episodes at the fixed cap."""
    from analyze import DRAWS, load_cell
    from summarize import mean_iou
    draws = np.random.default_rng(2701).multinomial(40, np.full(40, 1 / 40), DRAWS)
    combined = []
    for method, grid in receipt["designs"].items():
        eligible = sorted((row for row in grid if row["ms"] <= receipt["latency_cap"]),
                          key=lambda row: row["ms"])
        simulations = []
        for trial in eligible:
            _, _, _, counts = load_cell(result_path("calibration", trial["setting"]))
            assert len(counts) == 40
            pooled = draws @ counts.reshape(40, -1)
            simulations.append(mean_iou(pooled.reshape(DRAWS, *counts.shape[1:])))
        wins = np.bincount(np.stack(simulations).argmax(axis=0), minlength=len(eligible)) / DRAWS
        shares = {row["setting"]: float(value) for row, value in zip(eligible, wins, strict=True)}
        combined.extend(dict(row, family=method, bootstrap_selection_fraction=shares.get(row["setting"], 0.0))
                        for row in grid)
    return combined


def report():
    from analyze import load_cell
    receipt = choose()
    selected = receipt["chosen"]
    baseline = load_cell(result_path("validation", selected["mlmp"]))
    names = dict.fromkeys([selected["mlmp"], selected["trace"], NATIVE, TRACE_REFERENCE])
    rows = [observation("validation", cell_by_name(name), baseline) for name in names]
    train = json.loads((TARGET / "manifest.json").read_text())
    train_ids = {Path(row["image"]).stem for row in train["pairs"]}
    validation_ids = {Path(path).stem for item in baseline[2] for path in item["images"]}
    assert len(train_ids) == 560 and len(validation_ids) == 5000
    assert not train_ids.intersection(validation_ids)
    for filename, values in (("train_budget_calibration.csv", calibration_stability(receipt)),
                             ("train_budget_validation.csv", rows)):
        with (OUT / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    for row in rows:
        print(row, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("grid", "run", "select", "validation-grid", "report"))
    parser.add_argument("phase", nargs="?", choices=("calibration", "validation"))
    parser.add_argument("name", nargs="?")
    options = parser.parse_args()
    if options.command == "grid":
        for first, grid in zip(DESIGN["mlmp"], DESIGN["trace"], strict=True):
            print(first[0])
            print(grid[0])
    elif options.command == "run":
        run(options.phase, cell_by_name(options.name))
    elif options.command == "select":
        choose()
    elif options.command == "validation-grid":
        selected = json.loads((RUNS / "selection.json").read_text())["chosen"]
        for point in dict.fromkeys([selected["mlmp"], selected["trace"], NATIVE, TRACE_REFERENCE]):
            print(point)
    else:
        report()


if __name__ == "__main__":
    main()
