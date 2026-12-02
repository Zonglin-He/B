"""Paired analysis of candidate utility and held-out conditional prediction."""

from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np
from scipy.stats import rankdata

from weight_factor import class_weights

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "quality_only_supplement"))
from analyze import DRAWS

DATASETS = ("coco_cd", "coco_object", "ade20k")
BOOTSTRAP_SEED = 2701
FOLD_SEED = 83571


def loads(dataset):
    root = OUT / "gradient_audit_study" / dataset
    protocol = json.loads((root / "protocol.json").read_text())
    episodes = [json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()]
    expected = {"coco_cd": (496, 124, 4), "coco_object": (504, 36, 34), "ade20k": (2000, 500, 8)}
    images, count, cap = expected[dataset]
    assert not protocol["check_only"]
    assert protocol["images"] == images and protocol["episodes"] == len(episodes) == count
    assert protocol["candidate_config"]["trace_max_regions"] == cap
    assert protocol["candidate_config"]["gradient_precision"] == "float32"
    assert protocol["candidate_config"]["direction"] == "macro_class_pixel_NLL"
    paths = [row["images"] for row in episodes]
    assert hashlib.sha256(json.dumps(paths).encode()).hexdigest() == protocol["order_sha256"]
    assert len({name for row in paths for name in row}) == sum(map(len, paths)) == images
    assert episodes[0]["checked_direct"]["candidates"] >= 3
    reference = {
        "coco_cd": OUT / "weight_factor_study/mixed_both_quality/quality/episodes.jsonl",
        "coco_object": OUT.parent / "quality_only_supplement/mechanism_obj/quality/episodes.jsonl",
        "ade20k": OUT / "weight_factor_study/ade20k_fixed_quality/quality/episodes.jsonl",
    }[dataset]
    signatures = {}
    for line in reference.read_text().splitlines():
        row = json.loads(line)
        signatures[tuple(row["images"])] = row["candidate_sha256"]
    assert all(signatures[tuple(row["images"])] == row["candidate_sha256"] for row in episodes)
    return protocol, episodes


def rank_correlation(x, y):
    x = rankdata(x)
    y = rankdata(y)
    x -= x.mean()
    y -= y.mean()
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return np.dot(x, y) / scale if scale else 0.0


def fit_predict(start, end, labels):
    regularizer = 0.1 * np.eye(start.shape[1])
    regularizer[0, 0] = 0.0
    weights = np.linalg.solve(start.T @ start + regularizer, start.T @ labels)
    return end @ weights


def heldout_prediction(episodes, cluster, num_classes, labeled=True):
    controls, probes, targets, membership, groups = [], [], [], [], []
    total = 0
    for index, episode in enumerate(episodes):
        rows = episode["regions"]
        total += len(rows)
        rows = [row for row in rows if row["purity"] is not None]
        assert len(rows) >= 3
        confidence = np.array([row["confidence"] for row in rows])
        q = np.array([row["q"] for row in rows])
        purity = np.array([row["purity"] for row in rows])
        entropy = np.array([row["entropy"] for row in rows])
        log_area = np.log2([row["area"] for row in rows]) / 8.0
        labels = [row["label"] for row in rows]
        utility = np.array([row["utility"] for row in rows])
        extra = np.column_stack((q, q**2, q * confidence))
        inputs = [np.ones(len(rows)), confidence, confidence**2, log_area, log_area**2,
                  entropy, entropy**2, np.eye(num_classes)[labels, 1:]]
        if labeled:
            inputs.extend((purity, purity**2, confidence * purity))
        controls.append(np.column_stack(inputs))
        probes.append(extra)
        targets.append((rankdata(utility) - 0.5) / len(rows))
        membership.extend([index] * len(rows))
        groups.extend([cluster[index]] * len(rows))
    simple = np.concatenate(controls)
    augmented = np.column_stack((simple, np.concatenate(probes)))
    target = np.concatenate(targets)
    membership, groups = np.asarray(membership), np.asarray(groups)
    predictions = np.empty((2, len(target)))
    blocks = np.unique(groups)
    for fold in np.array_split(np.random.default_rng(FOLD_SEED).permutation(blocks), 5):
        heldout = np.isin(groups, fold)
        fitted = ~heldout
        for method, design in enumerate((simple, augmented)):
            predictions[method, heldout] = fit_predict(design[fitted], design[heldout], target[fitted])

    changes, baseline, with_score = [], [], []
    for index in range(len(episodes)):
        mask = membership == index
        vals = [rank_correlation(method[mask], target[mask]) for method in predictions]
        baseline.append(vals[0])
        with_score.append(vals[1])
        changes.append(vals[1] - vals[0])
    prefix = "partial_rank" if labeled else "unlabeled_rank"
    values = {f"{prefix}_baseline": np.array(baseline), f"{prefix}_two_view": np.array(with_score),
              f"{prefix}_increment": np.array(changes)}
    return values, len(target), total


def utility_metrics(episodes):
    by_episode = []
    for episode in episodes:
        regions = episode["regions"]
        q, confidence, label, utility = [np.array([row[key] for row in regions])
                                        for key in ("q", "confidence", "label", "utility")]
        scale = np.mean(np.abs(utility))
        assert scale > 0 and np.isfinite(scale)
        values = {mode: np.average(utility, weights=class_weights(q, confidence, label, mode)) / scale
                  for mode in ("confidence", "class_only", "within_only", "quality", "equal_class", "mean_class")}
        rank_q = rank_correlation(q, utility)
        rank_confidence = rank_correlation(confidence, utility)
        by_episode.append(dict(
            rank_q=rank_q,
            rank_confidence=rank_confidence,
            rank_q_minus_confidence=rank_q - rank_confidence,
            weighted_q_minus_confidence=values["quality"] - values["confidence"],
            weighted_class_main=(values["class_only"] - values["confidence"]
                                 + values["quality"] - values["within_only"]) / 2,
            weighted_within_main=(values["within_only"] - values["confidence"]
                                  + values["quality"] - values["class_only"]) / 2,
            weighted_equal_minus_q=values["equal_class"] - values["quality"],
            weighted_mean_minus_q=values["mean_class"] - values["quality"],
        ))
    return {key: np.array([episode[key] for episode in by_episode]) for key in by_episode[0]}


def background_shares(episodes):
    result = {}
    for mode in ("confidence", "quality", "equal_class", "mean_class"):
        shares = []
        for episode in episodes:
            regions = episode["regions"]
            q, confidence, label = [np.array([row[key] for row in regions])
                                    for key in ("q", "confidence", "label")]
            weights = class_weights(q, confidence, label, mode)
            shares.append(100 * np.average(label == 0, weights=weights))
        result[f"background_share_{mode}"] = np.array(shares)
    return result


def main():
    results = []
    for dataset in DATASETS:
        protocol, episodes = loads(dataset)
        per_block = 4 if dataset == "coco_cd" else 1
        clusters = np.arange(len(episodes)) // per_block
        assert len(episodes) % per_block == 0
        size = len(np.unique(clusters))
        draws = np.random.default_rng(BOOTSTRAP_SEED).multinomial(size, np.full(size, 1 / size), DRAWS)
        metrics = utility_metrics(episodes)
        if dataset == "coco_cd":
            assert protocol["classes"][0] == "background"
            metrics.update(background_shares(episodes))
        ranks, eligible, total = heldout_prediction(episodes, clusters, len(protocol["classes"]))
        metrics.update(ranks)
        unlabeled_ranks, eligible_unlabeled, total_unlabeled = heldout_prediction(
            episodes, clusters, len(protocol["classes"]), labeled=False)
        assert (eligible, total) == (eligible_unlabeled, total_unlabeled)
        metrics.update(unlabeled_ranks)
        for key, values in metrics.items():
            assert np.isfinite(values).all()
            block_means = values.reshape(size, per_block).mean(1)
            simulated = draws @ block_means / size
            lo, hi = np.quantile(simulated, [0.025, 0.975])
            results.append(dict(dataset=dataset, images=protocol["images"], candidates=total,
                                with_valid_purity=eligible, measure=key, estimate=float(values.mean()),
                                lo=lo, hi=hi))
    with (OUT / "gradient_audit_study.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Verified offline gradient audits on {len(DATASETS)} datasets.")


if __name__ == "__main__":
    main()
