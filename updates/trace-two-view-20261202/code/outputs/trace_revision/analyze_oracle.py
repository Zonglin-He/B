"""Audit label-informed weights against methods using the same candidate masks."""

from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
SUPPLEMENT = OUT.parent / "quality_only_supplement"
sys.path.insert(0, str(SUPPLEMENT))
from analyze import interval, load_cell
from summarize import summarize_cell


def restrict(cell, episodes):
    protocol, _, rows, _ = cell
    by_episode = {tuple(row["images"]): row for row in rows}
    selected = [by_episode[tuple(row["images"])] for row in episodes]
    paths = [row["images"] for row in selected]
    identity = hashlib.sha256(json.dumps(paths).encode()).hexdigest()
    common = dict(protocol, order_sha256=identity, images=sum(map(len, paths)))
    result = summarize_cell(common, selected)
    return common, result, selected, np.asarray([r["counts"] for r in selected])


def expected_purity(weight_rows, oracle_rows):
    episode_values = []
    for row, ref in zip(weight_rows, oracle_rows, strict=True):
        weights = np.asarray(row["weights"])
        if weights.sum() > 0:
            episode_values.append(np.average(ref["weights"], weights=weights))
    return 100 * float(np.mean(episode_values))


def background_mass(weight_rows, labeled_rows):
    shares = []
    for row, labels in zip(weight_rows, labeled_rows, strict=True):
        weights = np.asarray(row["weights"])
        categories = np.array([region["cls"] for region in labels["candidates"]])
        assert weights.shape == categories.shape
        if weights.sum() > 0:
            shares.append(np.average(categories == 0, weights=weights))
    return 100 * float(np.mean(shares))


def main():
    metrics, differences = [], []
    for dataset in ("coco_cd", "coco_object"):
        oracle = load_cell(OUT / "oracle_study" / dataset / "quality" / "result.json")
        assert oracle[1]["images"] == {"coco_object": 504, "coco_cd": 500}[dataset]
        assert oracle[0]["method_config"]["uses_pixel_labels_for_weights"]
        cells = {"oracle": oracle}
        for method in ("quality", "uniform", "confidence"):
            if dataset == "coco_object":
                baseline = load_cell(SUPPLEMENT / "mechanism_obj" / method / "result.json")
                eligible = baseline[2]
                chosen = sorted(np.random.default_rng(20261201).choice(len(eligible), 36, replace=False))
                assert [eligible[i]["images"] for i in chosen] == [row["images"] for row in oracle[2]]
            elif method == "quality":
                baseline = load_cell(SUPPLEMENT / "audit_cd" / method / "result.json")
            else:
                baseline = load_cell(OUT / "oracle_study" / "coco_cd" / method / "result.json")
            cells[method] = restrict(baseline, oracle[2])
        if dataset == "coco_cd":
            mass_path = OUT / "oracle_study" / "coco_cd_mass_matched" / "quality" / "result.json"
            if mass_path.is_file():
                cell = load_cell(mass_path)
                assert cell[0]["method_config"]["fixed_canonical_class_mass"] == "two_view_trace"
                cells["class_matched"] = cell
        for method, cell in cells.items():
            assert cell[0]["dataset_config"] == oracle[0]["dataset_config"]
            assert cell[0]["queries"] == oracle[0]["queries"]
            for parameter in ("trace_max_regions", "lr", "steps", "backbone", "vision_outputs"):
                assert cell[0]["method_config"][parameter] == oracle[0]["method_config"][parameter]
            signatures = ("candidate_sha256", "selected_candidates")
            for comparison, reference in zip(cell[2], oracle[2], strict=True):
                assert all(comparison[key] == reference[key] for key in signatures)
            num_positive = sum(sum(weight > 0 for weight in row["weights"]) for row in cell[2])
            metrics.append(dict(dataset=dataset, images=oracle[1]["images"], method=method, mIoU=cell[1]["mIoU"],
                                candidates=cell[1]["selected_candidates"], positive_weights=num_positive,
                                expected_purity_pct=expected_purity(cell[2], oracle[2]),
                                background_mass_pct=background_mass(cell[2], cells["quality"][2])
                                if dataset == "coco_cd" else None,
                                empty_updates=sum(not row["steps"] for row in cell[2])))
        if "class_matched" in cells:
            for matched, quality in zip(cells["class_matched"][2], cells["quality"][2], strict=True):
                labels = [candidate["cls"] for candidate in quality["candidates"]]
                np.testing.assert_allclose(
                    np.bincount(labels, weights=matched["weights"], minlength=3),
                    np.bincount(labels, weights=quality["weights"], minlength=3), rtol=1e-6, atol=1e-7)
        pairs = [("oracle", "quality"), ("oracle", "uniform"), ("oracle", "confidence"),
                 ("quality", "confidence"), ("quality", "uniform")]
        if "class_matched" in cells:
            pairs.extend((("class_matched", "quality"), ("class_matched", "oracle")))
        for first, second in pairs:
            left, right = cells[first], cells[second]
            lower, upper = interval(left, right)
            differences.append(dict(dataset=dataset, method_a=first, method_b=second,
                                    delta=left[1]["mIoU"] - right[1]["mIoU"], lo=lower, hi=upper))
    for filename, values in (("oracle_study.csv", metrics), ("oracle_contrasts.csv", differences)):
        with (OUT / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    print("Verified label-informed weights on the same candidate masks and evaluation episodes.")


if __name__ == "__main__":
    main()
