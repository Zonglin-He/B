"""Run and verify the eight Table 1 datasets with the original two-view weights."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from datetime import datetime

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
PREVIOUS = OUT.parent / "paper_0728"
SNAPSHOT = OUT / "source"
sys.path.insert(0, str(SNAPSHOT))

ORDER = ("coco_cd", "voc20", "voc21", "waterbirds_seg", "pc59", "pc60", "coco_stuff", "coco_object")
DATASETS = json.loads((PREVIOUS / "environment_and_data.json").read_text())["datasets"]
BASELINE = {(r["dataset"], r["method"]): r for r in csv.DictReader((PREVIOUS / "table1.csv").open())}
SEEDS = (0, 1, 2)


def verify_seed(dataset, row):
    assert row["images"] == DATASETS[dataset]["count"], row
    assert len(row["intersection"]) == len(row["union"]) == DATASETS[dataset]["classes"], row
    for cross, union in zip(row["intersection"], row["union"], strict=True):
        assert 0 <= cross <= union, row
    values = [i / u for i, u in zip(row["intersection"], row["union"], strict=True) if u]
    assert round(100 * statistics.mean(values), 2) == row["mIoU"], row


def load_seeds(dataset):
    values = {}
    for seed in SEEDS:
        path = OUT / dataset / f"seed{seed}.json"
        if path.is_file():
            row = json.loads(path.read_text())
            assert row["seed"] == seed
            verify_seed(dataset, row)
            values[seed] = row["mIoU"]
    return values


def run_cell(dataset, seed):
    from trace_ovss import cli

    assert Path(cli.__file__).resolve().is_relative_to(SNAPSHOT)
    older_dir = "paper_protocol" if dataset in {"pc59", "pc60", "coco_object"} else "released"
    older = json.loads((PREVIOUS / older_dir / dataset / "summary.json").read_text())["config"]
    cli_args = cli.build_parser().parse_args([
        "--dataset", dataset, "--data-dir", older["data_dir"],
        "--output", str(OUT), "--trace-reliability", "two-view",
        "--cls-entropy-weight", "0", "--seed", str(seed), "--trials", str(3 - seed),
        "--device", "cuda", "--workers", "2",
        "--checkpoint-cache", str(Path.home() / ".cache/clip"),
    ])
    cfg = cli.resolved_config(cli_args)
    for field in ("dataset", "data_subdir", "batch_size", "lr", "steps",
                  "trace_max_regions", "trace_view_batch_size", "class_extensions"):
        assert cfg[field] == older[field], (dataset, field, cfg[field], older[field])
    for field in ("resize", "patch_size"):
        assert list(cfg[field]) == older[field], (dataset, field, cfg[field], older[field])
    assert cfg["patch_stride"] == older["patch_stride"]
    assert cfg["resize_backend"] == "pillow" and not cfg["shuffle_batches"]
    loader, vocab = cli.prepare_data(cfg, workers=0)
    samples = [[str(image), str(mask)] for image, mask in loader.dataset.samples]
    assert len(samples) == DATASETS[dataset]["count"] and len(vocab.classes) == DATASETS[dataset]["classes"]
    manifest = dict(images=len(samples), classes=list(vocab.classes),
                    ordered_pairs_sha256=hashlib.sha256(json.dumps(samples).encode()).hexdigest())
    (OUT / dataset).mkdir(parents=True, exist_ok=True)
    (OUT / dataset / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    metric = cli.SegmentationMetrics
    current_seed = seed

    class RecordedMetrics(metric):
        def __init__(self, *args):
            super().__init__(*args)
            self.images = 0

        def update(self, prediction, target):
            super().update(prediction, target)
            self.images += 1

        def compute(self):
            nonlocal current_seed
            scores = super().compute()
            row = dict(seed=current_seed, images=self.images, **scores,
                       intersection=self.intersection.long().tolist(), union=self.union.long().tolist())
            verify_seed(dataset, row)
            path = OUT / dataset / f"seed{current_seed}.json"
            temp = path.with_suffix(".part")
            temp.write_text(json.dumps(row, indent=2) + "\n")
            temp.replace(path)
            print(f"{dataset} seed={current_seed} {scores['mIoU']:.2f} mIoU ({self.images} images)", flush=True)
            current_seed += 1
            return scores

    cli.SegmentationMetrics = RecordedMetrics
    cli.run(cli_args)
    assert current_seed == 3


def write_table():
    fields = ["dataset", "images", "seed0", "seed1", "seed2", "quality_only_mean",
              "quality_only_sample_sd", "mlmp", "mlmp_source", "delta_vs_mlmp",
              "old_three_view_reproduction", "delta_vs_old_three_view"]
    path = OUT / "table1_quality_only.csv"
    tmp = path.with_suffix(".part")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for dataset in DATASETS:
            values = load_seeds(dataset)
            mlmp = BASELINE[(dataset, "MLMP")]
            ref = float(mlmp["run_mean"] or mlmp["paper_mean"])
            old = float(BASELINE[(dataset, "TRACE")]["run_mean"])
            row = dict(dataset=dataset, images=DATASETS[dataset]["count"], mlmp=f"{ref:.2f}",
                       mlmp_source=mlmp["source"], old_three_view_reproduction=f"{old:.2f}")
            row.update({f"seed{i}": f"{v:.2f}" for i, v in values.items()})
            if len(values) == 3:
                mean = statistics.mean(values.values())
                row.update(quality_only_mean=f"{mean:.2f}",
                           quality_only_sample_sd=f"{statistics.stdev(values.values()):.2f}",
                           delta_vs_mlmp=f"{mean-ref:+.2f}",
                           delta_vs_old_three_view=f"{mean-old:+.2f}")
            writer.writerow(row)
    tmp.replace(path)


def main():
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    failures = []
    with (PREVIOUS / "table1_gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for dataset in ORDER:
            values = load_seeds(dataset)
            assert list(values) == list(range(len(values)))
            if len(values) == 3:
                continue
            print(datetime.now().isoformat(timespec="seconds"), "starting", dataset, flush=True)
            with (OUT / f"{dataset}.log").open("a") as log:
                rc = subprocess.run(
                    [sys.executable, "-u", __file__, "--cell", dataset, "--seed", str(len(values))],
                    stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env,
                ).returncode
            if rc:
                failures.append((dataset, rc))
            write_table()
            print(datetime.now().isoformat(timespec="seconds"), "finished", dataset, rc, flush=True)
    (OUT / "queue_outcome.json").write_text(json.dumps(dict(failures=failures), indent=2) + "\n")
    assert not failures and all(len(load_seeds(d)) == 3 for d in DATASETS), failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", choices=ORDER)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=0)
    args = parser.parse_args()
    if args.cell:
        run_cell(args.cell, args.seed)
    else:
        main()
