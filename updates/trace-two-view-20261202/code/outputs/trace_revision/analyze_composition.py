"""Pair IoU counts by shared sixteen-image blocks across batch conditions."""

from pathlib import Path
import csv
import json
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "quality_only_supplement"))
from analyze import DRAWS, load_cell
from summarize import mean_iou

RUNS = OUT / "composition_study"
CONDITIONS = ("homogeneous", "mixed_class", "mixed_scene", "mixed_both", "large_mixed")
ARMS = ("quality", "mlmp", "frozen")
CONTRASTS = {
    "class_only": ("mixed_class", "homogeneous"),
    "scene_only": ("mixed_scene", "homogeneous"),
    "both": ("mixed_both", "homogeneous"),
    "size_at_both": ("large_mixed", "mixed_both"),
}


def samples(counts, draws):
    strata = len(counts)
    sampled = draws @ counts.reshape(strata, -1)
    return mean_iou(sampled.reshape(len(draws), *counts.shape[1:]))


def main():
    known_blocks, scores, boot = None, {}, {}
    draws = np.random.default_rng(2701).multinomial(31, np.full(31, 1 / 31), DRAWS)
    metrics = []
    common_data = None
    common_method, orders = {}, {}
    for composition in CONDITIONS:
        for arm in ARMS:
            protocol, result, episodes, counts = load_cell(RUNS / composition / arm / "result.json")
            config, method = protocol["dataset_config"], protocol["method_config"]
            bsize = config["batch_size"]
            assert bsize == (16 if composition == "large_mixed" else 4)
            assert result["images"] == 496 and method["paired_block_size"] == 16
            assert method["composition"] == composition and method["composition_seed"] == 309277
            method_parameters = {key: value for key, value in method.items() if key != "composition"}
            assert common_method.setdefault(arm, method_parameters) == method_parameters
            assert orders.setdefault(composition, protocol["order_sha256"]) == protocol["order_sha256"]

            if common_data is None:
                root = Path(config["data_dir"])
                release = json.loads((root / "annotations" / "instances_test_balanced.json").read_text())
                labels = {str(root / "images" / row["file_name"]): row["group_id"] for row in release["images"]}
                common_data = protocol["queries"], protocol["vocabulary"]
            assert common_data == (protocol["queries"], protocol["vocabulary"])
            expected = {
                "homogeneous": (1, 1), "mixed_class": (2, 1), "mixed_scene": (1, 2),
                "mixed_both": (2, 2), "large_mixed": (2, 2),
            }[composition]
            for row in episodes:
                foreground = {labels[image] // 2 for image in row["images"]}
                scenes = {labels[image] % 2 for image in row["images"]}
                assert (len(foreground), len(scenes)) == expected
                assert len(row["images"]) == bsize
                assert row["steps"] == (0 if arm == "frozen" else method["steps"])
            by_block = np.asarray([image for row in episodes for image in row["images"]]).reshape(31, 16)
            block_ids = [frozenset(block) for block in by_block]
            if known_blocks is None:
                known_blocks = block_ids
            assert known_blocks == block_ids

            recount = counts.reshape(31, 16 // bsize, *counts.shape[1:]).sum(axis=1)
            scores[arm, composition] = float(mean_iou(recount.sum(axis=0)))
            boot[arm, composition] = samples(recount, draws)
            metrics.append(dict(composition=composition, method=arm, batch=bsize,
                                images=496, mIoU=scores[arm, composition]))

    contrasts = []
    comparisons = ("mlmp", "frozen")
    for composition in CONDITIONS:
        for baseline in comparisons:
            estimate = scores["quality", composition] - scores[baseline, composition]
            lo, hi = np.quantile(boot["quality", composition] - boot[baseline, composition], [0.025, 0.975])
            contrasts.append(dict(contrast=composition, method=f"quality_vs_{baseline}",
                                  delta=estimate, lo=lo, hi=hi))
    for name, (treatment, control) in CONTRASTS.items():
        effects, uncertainty = {}, {}
        for arm in ARMS:
            effects[arm] = scores[arm, treatment] - scores[arm, control]
            uncertainty[arm] = boot[arm, treatment] - boot[arm, control]
            lo, hi = np.quantile(uncertainty[arm], [0.025, 0.975])
            contrasts.append(dict(contrast=name, method=arm, delta=effects[arm], lo=lo, hi=hi))
        for baseline in comparisons:
            lo, hi = np.quantile(uncertainty["quality"] - uncertainty[baseline], [0.025, 0.975])
            contrasts.append(dict(contrast=name, method=f"quality_vs_{baseline}",
                                  delta=effects["quality"] - effects[baseline], lo=lo, hi=hi))
    for filename, values in (("composition_study.csv", metrics), ("composition_contrasts.csv", contrasts)):
        with (OUT / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    print("Verified 31 paired blocks across 15 composition runs.")


if __name__ == "__main__":
    main()
