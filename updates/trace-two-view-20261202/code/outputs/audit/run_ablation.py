"""Paired audit of the released settings. Run from the TRACE repository root."""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from trace_ovss.cli import (build_patch_image_ids, build_patch_valid_mask,
                            collapse_class_extensions, set_global_seed)
from trace_ovss.configs import VISION_OUTPUTS, best_config
from trace_ovss.data import prepare_data
from trace_ovss.data.datasets import trace_collate
from trace_ovss.data.roles import class_roles_for, extend_class_roles
from trace_ovss.evaluation import SegmentationMetrics, aggregate_patch_logits
from trace_ovss.method.trace import TRACE

OUT = Path(__file__).resolve().parent
VARIANTS = ["frozen", "uniform", "confidence", "short", "full"]


def control_views(mode):
    def score(images, probabilities, candidates):
        return [dict(c, reliability=1.0 if mode == "uniform" else c["confidence"])
                for c in candidates]
    return score


def evaluate(method, variant, data, cfg, mapping, class_count, groups=None):
    x = data["img_patches"].cuda()
    valid = build_patch_valid_mask(data["meta"], cfg["patch_size"], cfg["patch_stride"], x.device)
    ids = build_patch_image_ids(data["meta"], x.device)
    method.steps = max(1, cfg["steps"] // 3) if variant in ("short", "k8_short") else cfg["steps"]
    method.trace_max_regions = min(8, cfg["trace_max_regions"]) if variant in ("k8", "k8_short") else cfg["trace_max_regions"]
    if variant in ("uniform", "confidence"):
        method.evaluate_trace_views = control_views(variant)
    elif variant == "no_residual_penalty":
        def quality_views(images, probabilities, candidates):
            scored = TRACE.evaluate_trace_views(method, images, probabilities, candidates)
            return [dict(s, reliability=s["quality"]) for s in scored]
        method.evaluate_trace_views = quality_views
    else:
        method.__dict__.pop("evaluate_trace_views", None)
    if variant == "frozen":
        method.reset()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    losses = [] if variant == "frozen" else method.adapt(x, valid_mask=valid, image_ids=ids)
    logits = method.evaluate(x)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    if variant != "frozen" and (len(losses) != method.steps or not np.isfinite(losses).all()):
        raise RuntimeError(f"Invalid adaptation trajectory: {losses}")
    result = SegmentationMetrics(class_count)
    grids = aggregate_patch_logits(logits, data["meta"]["patch_grid_shape"],
                                  data["meta"]["img_shape"], cfg["patch_size"], cfg["patch_stride"])
    by_group = {}
    for i, (grid, gt) in enumerate(zip(grids, data["gt"])):
        probs = grid.softmax(dim=0)
        if mapping is not None:
            probs = collapse_class_extensions(probs, mapping)
        prediction = probs.argmax(0)
        result.update(prediction, gt[0])
        if groups is not None:
            group = groups[data["meta"]["img_path"][i]]
            by_group.setdefault(group, SegmentationMetrics(class_count)).update(prediction, gt[0])
    record = dict(seconds=seconds, updates=len(losses), intersection=result.intersection.tolist(),
                  predicted=result.predicted.tolist(), target=result.target.tolist())
    if by_group:
        record["groups"] = {g: {k: getattr(m, k).tolist() for k in ("intersection", "predicted", "target")}
                            for g, m in by_group.items()}
    if variant == "full":
        stats = method.last_candidate_stats
        truth = data["gt_patches"]
        rows = []
        for s in stats:
            mask = torch.from_numpy(s["region"])
            labels = F.interpolate(truth[s["batch_idx"]:s["batch_idx"] + 1].float(),
                                   size=mask.shape, mode="nearest")[0, 0][mask]
            labels = labels[labels != 255]
            cls = mapping[s["class_idx"]] if mapping is not None else s["class_idx"]
            purity = (labels == cls).float().mean().item() if labels.numel() else None
            rows.append(dict(area=s["area"], confidence=s["confidence"], rho=s["reliability"],
                             role=s["role"], dominance=s["dominance"], purity=purity))
        record["regions"] = rows
        record["views"] = method.last_reliability_summary["diagnostic_views"]
    return record


def main(alias, count, seed, extra=False):
    set_global_seed(0)
    torch.set_num_threads(2)
    cfg = best_config(alias, "data")
    loader, vocab = prepare_data(cfg, workers=0)
    dataset = loader.dataset
    roles = class_roles_for(cfg["dataset"], vocab.classes)
    classes, mapping = vocab.classes, None
    if cfg["class_extensions"]:
        classes, mapping = vocab.extensions, vocab.extension_to_class
        roles = extend_class_roles(roles, mapping)
    method = TRACE(classes=classes, class_roles=roles, lr=cfg["lr"], steps=cfg["steps"],
                   trace_max_regions=cfg["trace_max_regions"],
                   trace_view_batch_size=cfg["trace_view_batch_size"],
                   vision_outputs=VISION_OUTPUTS, device="cuda")
    named = dict(method.model.named_parameters())
    snapshot = sum(v.numel() * v.element_size() for v in method.model_state.values())
    adapted = sum(p.numel() * p.element_size() for p in named.values() if p.requires_grad)
    bs = cfg["batch_size"]
    groups = None
    if alias == "waterbirds_seg":
        root = dataset.data_dir / "images"
        rows = list(csv.DictReader((root / "metadata.csv").open()))
        groups = {str(root / r["img_filename"]): int(r["group_id"]) for r in rows if r["split"] == "1"}
        dataset.samples = [pair for pair in dataset.samples if str(pair[0]) in groups]
        assert len(dataset) == len(groups) == 296
        batches = range((len(dataset) + bs - 1) // bs)
        if count != len(batches):
            raise ValueError("Use 19 batches for the complete Waterbirds validation split")
    else:
        batches = np.random.default_rng(seed).choice(len(dataset)//bs, size=count, replace=False)
    order_rng = random.Random(seed)
    meta = dict(dataset=alias, sample_seed=seed, model_seed=0, population=len(dataset),
                batch_size=bs, source_snapshot_bytes=snapshot, trainable_bytes=adapted,
                classes=list(vocab.classes), steps=cfg["steps"], k=cfg["trace_max_regions"],
                lr=cfg["lr"], torch=str(torch.__version__), device=torch.cuda.get_device_name())
    print(meta | {"classes":len(vocab.classes)}, flush=True)
    # Warm up frozen and full paths on a non-measured batch before timing.
    warm_idx = next((i for i in range(len(dataset)//bs) if i not in batches), 0)
    warm = trace_collate([dataset[j] for j in range(warm_idx*bs,(warm_idx+1)*bs)])
    evaluate(method, "full", warm, cfg, mapping, len(vocab.classes))
    suffix = "_extra" if extra else ""
    with (OUT / f"{alias}_{seed}{suffix}.jsonl").open("w") as f:
        print(json.dumps(meta), file=f, flush=True)
        for n, idx in enumerate(batches):
            idx = int(idx)
            data = trace_collate([dataset[j] for j in range(idx*bs,min(len(dataset),(idx+1)*bs))])
            order = ["k8", "k8_short", "no_residual_penalty"] if extra else VARIANTS.copy()
            if groups is not None:
                order.append("no_residual_penalty")
            order_rng.shuffle(order)
            results = {v:evaluate(method,v,data,cfg,mapping,len(vocab.classes),groups) for v in order}
            row = dict(batch_index=idx, images=[str(Path(p).relative_to(dataset.data_dir))
                       for p in data["meta"]["img_path"]], results=results)
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(alias, n+1, "/", count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("batch_count", type=int)
    p.add_argument("--seed", type=int, default=117)
    p.add_argument("--extra", action="store_true", help="COCO-Stuff paired K and residual ablations")
    args = p.parse_args()
    if args.extra and args.dataset != "coco_stuff":
        p.error("--extra is intended for coco_stuff")
    main(args.dataset, args.batch_count, args.seed, args.extra)
