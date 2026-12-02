"""Freeze a pilot-selected setting and verify paired evaluation records."""

from pathlib import Path
import argparse
import csv
import json
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "quality_only_supplement"))
from analyze import interval, load_cell

RUNS = OUT / "latency_study"
GRID = ((4, 6), (8, 4), (8, 5), (8, 6), (12, 4), (16, 4))
LIMIT = 1.05


def load(name, arm="quality"):
    return load_cell(RUNS / name / arm / "result.json")


def manifest(cell):
    return [tuple(row["images"]) for row in cell[2]]


def summarize(cell, mlmp, phase):
    spec, result, episodes, _ = cell
    baseline = mlmp[1]
    config = spec["method_config"]
    assert spec["queries"] == mlmp[0]["queries"] and spec["vocabulary"] == mlmp[0]["vocabulary"]
    assert spec["dataset_config"] == mlmp[0]["dataset_config"] and manifest(cell) == manifest(mlmp)
    assert config["cohort"] == phase and not config["profile"]
    assert all(row["steps"] == config["steps"] for row in episodes)
    low, high = interval(cell, mlmp)
    timing = episodes[2:]
    images = sum(len(row["images"]) for row in timing)
    assert images == result["measured_images"]
    return dict(
        phase=phase, run=spec["name"], implementation=config["implementation"],
        assignment=config["diagnostic_assignment"], k=config.get("trace_max_regions"),
        steps=config["steps"], lr=config["lr"], images=result["images"], mIoU=result["mIoU"],
        delta_vs_mlmp=result["mIoU"] - baseline["mIoU"], lo=low, hi=high,
        ms=result["ms_per_image"], mlmp_ms=baseline["ms_per_image"],
        ratio=result["ms_per_image"] / baseline["ms_per_image"],
        p95_episode_ms_per_image=np.quantile(
            [1000 * row["seconds"] / len(row["images"]) for row in timing], 0.95),
        adaptation_ms=1000 * sum(row["adaptation_seconds"] for row in timing) / images,
        peak_mib=result["peak_mib"], diagnostic_views_per_image=result["diagnostics_per_image"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    pilot = load("pilot_mlmp", "mlmp")
    assert pilot[1]["images"] == 504
    rows = [summarize(pilot, pilot, "pilot")]
    for name in ("pilot_shared_k8_s4", "pilot_packed_exact_k8_s4"):
        rows.append(summarize(load(name), pilot, "pilot"))
    grid = [summarize(load(f"pilot_packed_k{k}_s{steps}"), pilot, "pilot") for k, steps in GRID]
    rows.extend(grid)
    eligible = [row for row in grid if row["ratio"] <= LIMIT]
    chosen = max(eligible, key=lambda row: (row["mIoU"], -row["ratio"])) if eligible else None
    decision = dict(max_pilot_latency_ratio=LIMIT, pilot_batch_size=14, pilot_images=504,
                    pilot_seed=20261201, grid=GRID, chosen=chosen,
                    selection="Highest pilot mIoU within the latency limit, then lower latency.")
    decision = json.loads(json.dumps(decision))
    receipt = RUNS / "pilot_selection.json"
    if receipt.exists():
        assert json.loads(receipt.read_text()) == decision, "Previously frozen selection changed."
    else:
        evaluate = receipt.with_suffix(".part")
        evaluate.write_text(json.dumps(decision, indent=2) + "\n")
        evaluate.replace(receipt)
    if args.holdout:
        assert chosen is not None
        baseline = load("holdout_mlmp", "mlmp")
        same_k = load("holdout_packed_k8_s4")
        names = [row["run"].replace("pilot_", "holdout_", 1) for row in (chosen,)]
        variants = [same_k]
        if same_k[0]["name"] not in names:
            variants.extend(load(name) for name in names)
        pilot_ids = {item for episode in manifest(pilot) for item in episode}
        heldout_ids = {item for episode in manifest(baseline) for item in episode}
        assert baseline[1]["images"] == len(heldout_ids) == 4496
        assert len(pilot_ids) == 504 and pilot_ids.isdisjoint(heldout_ids)
        assert len(pilot_ids | heldout_ids) == 5000
        for variant in variants:
            match = next(row for row in grid if row["run"].replace("pilot_", "holdout_", 1) == variant[0]["name"])
            config = variant[0]["method_config"]
            assert (config["trace_max_regions"], config["steps"], config["lr"]) == (
                match["k"], match["steps"], match["lr"])
        rows.extend(summarize(cell, baseline, "holdout") for cell in (baseline, *variants))
    target = OUT / "latency_study.csv"
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["phase"], row["run"], f'{row["mIoU"]:.4f} mIoU, {row["ms"]:.2f} ms/image')
    print("Selected:", chosen["run"] if chosen else "none eligible")


if __name__ == "__main__":
    main()
