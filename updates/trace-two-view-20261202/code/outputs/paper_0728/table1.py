"""Aggregate explicit three-seed runs for Table 1 of main_0728.pdf."""
from __future__ import annotations

import csv
import io
import json
import statistics
from pathlib import Path

OUT = Path(__file__).resolve().parent
NAMES = ["No Adapt", "TENT", "TPT", "WATT", "CLIPArTT", "MLMP", "TRACE"]
METHODS = ["noadapt", "tent", "tpt", "watt", "clipartt", "mlmp", "trace"]
# The source is Table 1 on page 7 of the user-supplied PDF.
ROWS = {
    "voc20": ("VOC20", "75.91 77.00/.04 75.93/.01 57.73/.06 72.77/.14 83.76/.00 83.96/.00"),
    "voc21": ("VOC21", "45.12 45.65/.02 45.17/.01 28.58/.05 39.50/.04 50.78/.02 52.16/.00"),
    "pc59": ("PC59", "28.23 28.73/.02 28.26/.01 16.55/.04 24.60/.03 31.95/.02 33.41/.00"),
    "pc60": ("PC60", "24.95 25.29/.01 24.98/.01 14.77/.03 21.88/.03 27.99/.03 30.37/.00"),
    "coco_object": ("COCO Object", "23.80 24.88/.01 23.84/.01 14.14/.06 21.34/.03 28.84/.01 32.00/.00"),
    "coco_stuff": ("COCO-Stuff", "18.34 18.76/.01 18.35/.01 9.49/.02 15.48/.01 21.25/.01 21.50/.00"),
    "coco_cd": ("COCO-CD", "61.14/.00 73.32/.11 68.56/.41 39.13/.38 55.63/.17 71.75/.12 75.13/.00"),
    "waterbirds_seg": ("Waterbirds-Seg", "46.57/.00 54.33/.02 54.19/.16 22.23/.03 28.29/.05 51.21/.02 55.34/.00"),
}
LOCAL = {"waterbirds_seg", "coco_cd"}
RECOVERED = {"pc59", "pc60", "coco_object"}
MLMP_PAPER = "https://proceedings.neurips.cc/paper_files/paper/2025/file/6c5b82193c5d8e6aa5806239676ddc97-Paper-Conference.pdf"

def save(name, text):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)

def scores(dataset, method, directory):
    if method == "trace":
        path = OUT / directory / dataset / "summary.json"
        if not path.is_file():
            per_seed = {}
            for checkpoint in sorted(path.parent.glob("seed*.json")):
                value = json.loads(checkpoint.read_text())
                per_seed[value["seed"]] = value["mIoU"]
            return per_seed
        result = json.loads(path.read_text())
        assert result["dataset"] == dataset
        values = {r["seed"]: r["mIoU"] for r in result["trials"]}
        assert sorted(values) == [0, 1, 2]
        return values
    values = {}
    for path in sorted((OUT / directory / dataset / method).glob("seed*.json")):
        result = json.loads(path.read_text())
        assert result["dataset"] == dataset and result["method"] == method
        assert result["images"] == {"coco_cd": 500, "waterbirds_seg": 5322}[dataset]
        values[result["seed"]] = result["scores"]["mIoU"]
    return values

def fmt(value):
    return "" if value is None else f"{value:.2f}"

def main():
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["dataset", "method", "paper_mean", "paper_sd", "source", "seed0", "seed1",
                     "seed2", "run_mean", "run_sample_sd", "run_minus_paper"])
    for dataset, (name, source) in ROWS.items():
        for method, label, cell in zip(METHODS, NAMES, source.split(), strict=True):
            reference = cell.split("/")
            cited = method != "trace" and dataset not in LOCAL
            if method == "trace":
                directory = "paper_protocol" if dataset in RECOVERED else "released"
            else:
                directory = "local_baselines"
            values = {} if cited else scores(dataset, method, directory)
            complete = set(values) == {0, 1, 2}
            mean = statistics.mean(values.values()) if complete else None
            sd = statistics.stdev(values.values()) if complete else None
            delta = mean - float(reference[0]) if complete else None
            writer.writerow([dataset, label, reference[0], reference[1] if len(reference)>1 else "",
                             "MLMP Table 5" if cited else directory,
                             *[fmt(values.get(seed)) for seed in (0,1,2)], fmt(mean), fmt(sd), fmt(delta)])
    save("table1.csv", stream.getvalue())


if __name__ == "__main__":
    main()
