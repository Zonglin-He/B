"""Compare same-model region weights in independent scene-context strata."""

from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "quality_only_supplement"))
from analyze import DRAWS, load_cell

GROUPS = ("typical", "atypical")
METHODS = ("quality", "confidence", "uniform", "mlmp")


def iou(counts):
    intersection, union = np.moveaxis(counts, -2, 0)
    return 100 * np.divide(intersection, union, out=np.full(union.shape, np.nan), where=union > 0)


def load(method, digest, labels):
    root = OUT / "ade_context_study" / "fixed_l14" / method
    protocol, result, raw, _ = load_cell(root / "result.json")
    config = protocol["method_config"]
    assert config["context_manifest_sha256"] == digest
    previous = OUT / "transfer_study" / "ViT-L_14" / method
    prior_protocol = json.loads((previous / "protocol.json").read_text())
    for key in ("dataset", "order_sha256", "dataset_config", "queries", "vocabulary"):
        assert protocol[key] == prior_protocol[key]
    assert {key: value for key, value in config.items() if key != "context_manifest_sha256"} == (
        prior_protocol["method_config"])
    assert result["images"] == 2000 and result["episodes"] == 500
    assert protocol["backbone"] == "ViT-L/14" and config["lr"] == 0.001 and config["steps"] == 10
    if method != "mlmp":
        assert config["trace_max_regions"] == 8
    records = [json.loads(line) for line in (root / "context_episodes.jsonl").read_text().splitlines()]
    assert [r["images"] for r in raw] == [r["images"] for r in records]
    counts = np.array([r["counts"] for r in records])
    assert counts.shape == (500, 2, 2, 150)
    assert np.all(counts[:, :, 0] <= counts[:, :, 1])
    mask = np.ones(150, bool)
    mask[labels] = False
    assert not counts[..., mask].any()
    return protocol["order_sha256"], result["mIoU"], counts[..., labels]


def main():
    manifest = OUT / "ade_context_manifest.csv"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    audit = json.loads((OUT / "ade_context_manifest.json").read_text())
    labels = [row["label"] for row in audit["labels"]]
    report = list(csv.DictReader(manifest.open()))
    pairs = {group: sum(row["group"] == group for row in report) for group in GROUPS}
    resampling = np.random.default_rng(2701).multinomial(500, np.full(500, 1 / 500), DRAWS)
    observed, sampled, order, aggregate = {}, {}, None, {}
    for method in METHODS:
        identity, aggregate[method], counts = load(method, digest, labels)
        if order is None:
            order = identity
        assert identity == order
        observed[method] = iou(counts.sum(axis=0))
        pooled = resampling @ counts.reshape(len(counts), -1)
        sampled[method] = iou(pooled.reshape(DRAWS, 2, 2, len(labels)))
    rows = []
    for method in METHODS[1:]:
        difference = observed["quality"] - observed[method]
        simulation = sampled["quality"] - sampled[method]
        for index, group in enumerate(GROUPS):
            lo, hi = np.quantile(np.nanmean(simulation[:, index], axis=1), [0.025, 0.975])
            rows.append(dict(comparison=method, group=group, classes=len(labels), image_class_pairs=pairs[group],
                             quality=float(np.mean(observed["quality"][index])), baseline=float(np.mean(
                                 observed[method][index])), delta=float(np.mean(difference[index])), lo=lo, hi=hi))
        lo, hi = np.quantile(np.nanmean(simulation[:, 1] - simulation[:, 0], axis=1), [0.025, 0.975])
        rows.append(dict(comparison=method, group="atypical_minus_typical", classes=len(labels),
                         image_class_pairs=len(report), quality=None, baseline=None,
                         delta=float(np.mean(difference[1] - difference[0])), lo=lo, hi=hi))
    with (OUT / "ade20k_context.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Aggregate mIoU:", aggregate)
    print(f"Verified context comparisons over {len(labels)} classes and {len(report)} class/image pairs.")


if __name__ == "__main__":
    main()
