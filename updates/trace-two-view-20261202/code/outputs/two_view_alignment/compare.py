"""Pair both support rules on identical released-configuration episodes."""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT.parent / "audit"))

from summarize import KEYS, miou
from trace_ovss.cli import (
    build_patch_image_ids, build_patch_valid_mask, collapse_class_extensions, set_global_seed,
)
from trace_ovss.configs import VISION_OUTPUTS, best_config
from trace_ovss.data import prepare_data
from trace_ovss.data.datasets import trace_collate
from trace_ovss.data.roles import class_roles_for, extend_class_roles
from trace_ovss.evaluation import SegmentationMetrics, aggregate_patch_logits
from trace_ovss.method.trace import TRACE

MODES = ("two-view", "two-view-aligned")
SAMPLE_SEED = 20261201
BOOTSTRAP_SEED = 2701


def evaluate(method, mode, data, config, mapping, num_classes, ignore_index):
    inputs = data["img_patches"].cuda()
    meta = data["meta"]
    patch_size, stride = config["patch_size"], config["patch_stride"]
    valid = build_patch_valid_mask(meta, patch_size, stride, inputs.device)
    ids = build_patch_image_ids(meta, inputs.device)
    method.trace_reliability_mode = mode
    torch.cuda.synchronize()
    started = time.perf_counter()
    losses = method.adapt(inputs, valid_mask=valid, image_ids=ids)
    logits = method.evaluate(inputs)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    stats = method.last_candidate_stats
    assert len(losses) == method.steps and np.isfinite(losses).all()
    assert method.last_reliability_summary["diagnostic_views"] == 2 * len(stats)
    reconstructed = aggregate_patch_logits(
        logits, meta["patch_grid_shape"], meta["img_shape"], patch_size, stride
    )
    metrics = SegmentationMetrics(num_classes, ignore_index)
    for grid, truth in zip(reconstructed, data["gt"], strict=True):
        probabilities = grid.softmax(dim=0)
        if mapping is not None:
            probabilities = collapse_class_extensions(probabilities, mapping)
        metrics.update(probabilities.argmax(dim=0), truth[0])
    ids = [(s["batch_idx"], s["class_idx"], s["component_idx"], s["area"]) for s in stats]
    return dict(counts=[getattr(metrics, key).long().tolist() for key in KEYS],
                seconds=elapsed, candidate_ids=ids, weights=[s["reliability"] for s in stats])


def summarize(rows, meta):
    totals = np.array([[row["arms"][mode]["counts"] for row in rows] for mode in MODES])
    points = miou(totals.sum(axis=1))
    n = len(rows)
    idx = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(4000, n))
    boot = miou(totals[:, idx].sum(axis=2))
    ci = np.quantile(boot[1] - boot[0], [0.025, 0.975])
    n_images = sum(len(row["images"]) for row in rows)
    times = [1000 * sum(row["arms"][mode]["seconds"] for row in rows) / n_images for mode in MODES]
    sizes = np.concatenate([[candidate[3] for candidate in row["candidate_ids"]] for row in rows])
    scores = np.array([np.concatenate([row["arms"][mode]["weights"] for row in rows]) for mode in MODES])
    delta = scores[1] - scores[0]
    group_metrics = {}
    for name, selected in (("up_to_4_tokens", sizes <= 4), ("above_4_tokens", sizes > 4)):
        group_metrics[name] = dict(
            candidates=int(selected.sum()),
            mean_raw_weight_by_mode=dict(zip(MODES, scores[:, selected].mean(axis=1).tolist())),
            fraction_with_lower_aligned_weight=float(np.mean(delta[selected] < -1e-7)),
        )
    return dict(
        **meta, images=n_images, episodes=n,
        mIoU=dict(zip(MODES, points.tolist())),
        aligned_minus_baseline=float(points[1] - points[0]),
        paired_episode_bootstrap_ci95=ci.tolist(),
        ms_per_image=dict(zip(MODES, times)),
        diagnostic_views_per_image=2 * len(sizes) / n_images,
        candidate_scores_by_size=group_metrics,
        observed_gt_classes=int((totals[0, :, 2].sum(axis=0) > 0).sum()),
    )


def main(dataset_alias):
    torch.set_num_threads(2)
    set_global_seed(0)
    config = best_config(dataset_alias, ROOT / "data")
    if dataset_alias == "coco_object":
        config["data_dir"] = ROOT / "data/coco_mlmp"
    loader, vocab = prepare_data(config, workers=0)
    dataset = loader.dataset
    episodes = list(loader.batch_sampler)
    expected = {"coco_cd": 500, "coco_object": 5000}[dataset_alias]
    assert len(dataset) == expected and sum(map(len, episodes)) == expected
    if dataset_alias == "coco_object":
        sampled = sorted(np.random.default_rng(SAMPLE_SEED).choice(
            len(episodes), size=30, replace=False
        ).tolist())
    else:
        sampled = list(range(len(episodes)))
    manifest = [[str(dataset.samples[i][0]) for i in episodes[j]] for j in sampled]
    meta = dict(dataset=dataset_alias, population=expected, sample_seed=SAMPLE_SEED, model_seed=0,
                config=config | {"data_dir": str(config["data_dir"]), "cls_entropy_weight": 0},
                order_sha256=hashlib.sha256(json.dumps(manifest).encode()).hexdigest())
    base_roles = class_roles_for(config["dataset"], vocab.classes)
    mapping = vocab.extension_to_class if config["class_extensions"] else None
    classes = vocab.classes if mapping is None else vocab.extensions
    roles = base_roles if mapping is None else extend_class_roles(base_roles, mapping)
    method = TRACE(classes=classes, class_roles=roles, lr=config["lr"], steps=config["steps"],
                   trace_max_regions=config["trace_max_regions"],
                   trace_view_batch_size=config["trace_view_batch_size"],
                   vision_outputs=VISION_OUTPUTS, device="cuda")
    warm = trace_collate([dataset[i] for i in episodes[sampled[0]]])
    for mode in MODES:
        evaluate(method, mode, warm, config, mapping, len(vocab.classes), dataset.ignore_index)
    rng = random.Random(SAMPLE_SEED)
    rows = []
    chosen_loader = DataLoader(dataset, batch_sampler=[episodes[i] for i in sampled],
                               collate_fn=trace_collate, num_workers=2, pin_memory=True)
    with (OUT / f"{dataset_alias}.jsonl").open("w") as output:
        print(json.dumps(meta), file=output, flush=True)
        for number, (batch_idx, paths, data) in enumerate(zip(sampled, manifest, chosen_loader, strict=True), 1):
            arms = list(MODES)
            rng.shuffle(arms)
            results = {
                mode: evaluate(method, mode, data, config, mapping, len(vocab.classes), dataset.ignore_index)
                for mode in arms
            }
            candidates = results[MODES[0]].pop("candidate_ids")
            assert results[MODES[1]].pop("candidate_ids") == candidates
            original, aligned = (np.asarray(results[mode]["weights"]) for mode in MODES)
            assert np.all(aligned <= original + 2e-7)
            assert data["meta"]["img_path"] == paths
            row = dict(batch_index=batch_idx, images=paths, candidate_ids=candidates, arms=results)
            rows.append(row)
            print(json.dumps(row), file=output, flush=True)
            print(f"{dataset_alias} {number}/{len(sampled)}", flush=True)
    summary = summarize(rows, meta)
    (OUT / f"{dataset_alias}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("coco_cd", "coco_object"))
    main(parser.parse_args().dataset)
