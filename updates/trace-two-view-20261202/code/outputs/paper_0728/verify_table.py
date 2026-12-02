"""Validate the source and seed coverage of published-table cells."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from table1 import LOCAL, METHODS, NAMES, RECOVERED, ROWS

OUT = Path(__file__).resolve().parent


def verify(allow_partial):
    data = json.loads((OUT/"environment_and_data.json").read_text())["datasets"]
    cells = list(csv.DictReader((OUT/"table1.csv").open()))
    assert len(cells) == 56
    assert len({(r["dataset"],r["method"]) for r in cells}) == 56
    assert sum(row["source"] == "MLMP Table 5" for row in cells) == 36
    completed = 0
    for row in cells:
        dataset = row["dataset"]
        idx = NAMES.index(row["method"])
        ref = ROWS[dataset][1].split()[idx].split("/")
        assert float(row["paper_mean"]) == float(ref[0])
        cols = [row[f"seed{s}"] for s in range(3)]
        if row["source"] == "MLMP Table 5":
            assert dataset not in LOCAL and idx < 6 and not any(cols)
            continue
        if not all(cols):
            assert allow_partial and not row["run_mean"], row
            continue

        values = [float(x) for x in cols]
        assert abs(float(row["run_mean"]) - statistics.mean(values)) <= 0.00501
        assert abs(float(row["run_sample_sd"]) - statistics.stdev(values)) <= 0.00501
        if row["method"] == "TRACE":
            folder = OUT/("paper_protocol" if dataset in RECOVERED else "released")/dataset
            obj = json.loads((folder/"summary.json").read_text())
            assert [r["mIoU"] for r in obj["trials"]] == values
            assert [r["seed"] for r in obj["trials"]] == [0,1,2]
            for path in folder.glob("seed*.json"):
                r = json.loads(path.read_text())
                assert r["images"] == data[dataset]["count"]
                if "intersection" in r:
                    components = [a/b for a,b in zip(r["intersection"],r["union"],strict=True) if b]
                    assert math.isclose(round(100*statistics.mean(components),2),r["mIoU"],abs_tol=1e-8)
        else:
            for seed, value in enumerate(values):
                path = OUT/"local_baselines"/dataset/METHODS[idx]/f"seed{seed}.json"
                r = json.loads(path.read_text())
                assert r["seed"] == seed and r["scores"]["mIoU"] == value
                assert r["images"] == data[dataset]["count"]
        completed += 1
    print(f"Verified 36 quoted cells and {completed}/20 complete local three-seed cells.")
    if not allow_partial:
        assert completed == 20


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    verify(parser.parse_args().partial)
