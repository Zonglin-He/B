"""Select an additional MLMP operating point on the latency pilot."""

from pathlib import Path
import argparse
import csv
import json

from analyze_latency import LIMIT, load, summarize

OUT = Path(__file__).resolve().parent
GRID = ((8, "0.0005"), (8, "0.001"), (8, "0.002"), (10, "0.0005"), (10, "0.002"))


def run_name(steps, lr):
    return f"pilot_mlmp_s{steps}_lr{lr.replace('.', 'p')}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    native = load("pilot_mlmp", "mlmp")
    grid = [summarize(native, native, "pilot")]
    for steps, lr in GRID:
        cell = load(run_name(steps, lr), "mlmp")
        assert cell[0]["method_config"]["steps"] == steps and cell[0]["method_config"]["lr"] == float(lr)
        grid.append(summarize(cell, native, "pilot"))
    chosen = max((row for row in grid if row["ratio"] <= LIMIT),
                 key=lambda row: (row["mIoU"], -row["ratio"]))
    dest = OUT / "latency_study" / "mlmp_pilot_selection.json"
    record = json.loads(json.dumps(dict(max_pilot_latency_ratio=LIMIT, choice=chosen, grid=grid)))
    if dest.exists():
        assert json.loads(dest.read_text()) == record
    else:
        dest.write_text(json.dumps(record, indent=2) + "\n")

    if args.holdout:
        budget = json.loads((dest.parent / "pilot_selection.json").read_text())["chosen"]
        assert budget is not None
        native_holdout = load("holdout_mlmp", "mlmp")
        baseline = load(chosen["run"].replace("pilot_", "holdout_", 1), "mlmp")
        trace = load(budget["run"].replace("pilot_", "holdout_", 1))
        rows = [
            summarize(native_holdout, native_holdout, "holdout"),
            summarize(baseline, native_holdout, "holdout"),
            summarize(trace, baseline, "holdout"),
        ]
        with (OUT / "latency_tuned_mlmp.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"MLMP selection: {chosen['run']}, {chosen['mIoU']:.4f} mIoU, {chosen['ms']:.2f} ms/image")


if __name__ == "__main__":
    main()
