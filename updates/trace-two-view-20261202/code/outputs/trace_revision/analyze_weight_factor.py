"""Paired factorial contrasts for class mass and within-class region scores."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "quality_only_supplement"))
from analyze import DRAWS, load_cell
from analyze_composition import samples
from summarize import mean_iou

FACTORS = ("confidence", "class_only", "within_only", "quality")
CONTRASTS = {
    "total": {"quality": 1.0, "confidence": -1.0},
    "class_main": {"class_only": 0.5, "confidence": -0.5, "quality": 0.5, "within_only": -0.5},
    "within_main": {"within_only": 0.5, "confidence": -0.5, "quality": 0.5, "class_only": -0.5},
    "interaction": {"quality": 1.0, "confidence": 1.0, "class_only": -1.0, "within_only": -1.0},
    "equal_vs_quality": {"equal_class": 1.0, "quality": -1.0},
    "mean_vs_quality": {"mean_class": 1.0, "quality": -1.0},
    "quality_vs_mlmp": {"quality": 1.0, "mlmp": -1.0},
    "equal_vs_mlmp": {"equal_class": 1.0, "mlmp": -1.0},
    "mean_vs_mlmp": {"mean_class": 1.0, "mlmp": -1.0},
    "equal_two_view_vs_confidence": {"equal_class": 1.0, "equal_confidence": -1.0},
}


def source(cohort, name):
    return OUT / "weight_factor_study" / f"{cohort}_{name}" / "quality" / "result.json"


def digest(episodes):
    return ([row["images"] for row in episodes], [row["candidate_sha256"] for row in episodes])


def linear(values, spec):
    return sum(coefficient * values[key] for key, coefficient in spec.items())


def cohort_results(cohort, names, draws):
    metrics, blocks = {}, None
    reference = load_cell(source(cohort, "quality"))
    native = reference[0]
    dataset = native["dataset"]
    assert dataset in {"ade20k", "coco_cd"}
    batch = native["dataset_config"]["batch_size"]
    assert native["images"] == (496 if dataset == "coco_cd" else 2000)
    assert batch == (16 if cohort == "large_mixed" else 4)
    for factor in names:
        protocol, result, episodes, counts = load_cell(source(cohort, factor))
        config = protocol["method_config"]
        assert config["factor_cohort"] == cohort and config["allocation_factor"] == factor
        for key in ("dataset", "order_sha256", "dataset_config", "queries", "vocabulary"):
            assert protocol[key] == native[key]
        if "cached_score_reference" in config:
            assert dataset == "ade20k" and config["cached_score_reference"] == "ade20k_fixed_quality"
        assert {key: val for key, val in config.items()
                if key not in {"allocation_factor", "cached_score_reference"}} == {
            key: val for key, val in native["method_config"].items() if key != "allocation_factor"
        }
        assert digest(episodes) == digest(reference[2])
        assert all(row["steps"] == config["steps"] for row in episodes)
        metrics[factor] = counts
    if dataset == "coco_cd":
        baseline = load_cell(OUT / "composition_study" / cohort / "mlmp" / "result.json")
        assert baseline[0]["order_sha256"] == native["order_sha256"]
        assert [e["images"] for e in baseline[2]] == [e["images"] for e in reference[2]]
        metrics["mlmp"] = baseline[3]
        blocks = [frozenset(block) for block in np.asarray(
            [name for e in reference[2] for name in e["images"]]).reshape(31, 16)]
        metrics = {method: counts.reshape(31, 16 // batch, *counts.shape[1:]).sum(1)
                   for method, counts in metrics.items()}
    else:
        for method in ("quality", "confidence"):
            previous = load_cell(OUT / "transfer_study" / "ViT-L_14" / method / "result.json")
            assert previous[0]["order_sha256"] == native["order_sha256"]
            delta = float(mean_iou(metrics[method].sum(axis=0))) - previous[1]["mIoU"]
            print(f"ADE20K {method} replay difference {delta:+.6f} mIoU points.")
    observed = {name: float(mean_iou(counts.sum(axis=0))) for name, counts in metrics.items()}
    sampled = {name: samples(counts, draws) for name, counts in metrics.items()}
    report = [dict(dataset=dataset, cohort=cohort, batch=batch, images=native["images"], method=name, mIoU=value)
              for name, value in observed.items()]
    comparisons = {name: (linear(observed, spec), linear(sampled, spec))
                   for name, spec in CONTRASTS.items() if spec.keys() <= observed.keys()}
    return report, comparisons, blocks


def contrast_rows(group, comparisons):
    for name, (delta, replicates) in comparisons.items():
        lo, hi = np.quantile(replicates, [0.025, 0.975])
        yield dict(cohort=group, contrast=name, delta=delta, lo=lo, hi=hi)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cd-only", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(2701)
    draws = rng.multinomial(31, np.full(31, 1 / 31), DRAWS)
    results, contrasts, all_comp, blocks = [], [], {}, None
    for cohort in ("mixed_both", "large_mixed", "ade20k_fixed"):
        if cohort == "ade20k_fixed" and args.cd_only:
            continue
        ade = cohort == "ade20k_fixed"
        names = (*FACTORS, "equal_class") if ade else (*FACTORS, "equal_class", "mean_class")
        if cohort == "mixed_both":
            names = (*names, "equal_confidence")
        sampling = rng.multinomial(500, np.full(500, 1 / 500), DRAWS) if ade else draws
        scores, comparisons, identities = cohort_results(cohort, names, sampling)
        results.extend(scores)
        contrasts.extend(contrast_rows(cohort, comparisons))
        if not ade:
            if blocks is None:
                blocks = identities
            assert blocks == identities
            all_comp[cohort] = comparisons
    small, large = (all_comp[name] for name in ("mixed_both", "large_mixed"))
    contrasts.extend(contrast_rows("b16_minus_b4",
                                  {key: (large[key][0] - small[key][0], large[key][1] - small[key][1])
                                   for key in large if key in small}))
    for filename, rows in (("weight_factor_study.csv", results), ("weight_factor_contrasts.csv", contrasts)):
        with (OUT / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("Verified factor comparisons on", len(results), "cells, including stored MLMP controls.")


if __name__ == "__main__":
    main()
