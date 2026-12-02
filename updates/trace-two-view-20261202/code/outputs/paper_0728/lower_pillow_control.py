"""Run the Table 1 local baselines with TRACE's released image preprocessing."""
from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
UPSTREAM = ROOT / "outputs/mlmp_comparison/upstream"
sys.path[:0] = [str(UPSTREAM), str(OUT / "source"), str(UPSTREAM.parent / "compat")]

from adapt import METHOD_CLASSES
from trace_ovss.configs import VISION_OUTPUTS, best_config
from trace_ovss.data import prepare_data
from trace_ovss.data.datasets import trace_collate
from trace_ovss.evaluation import SegmentationMetrics
from utils.misc import set_global_seeds

BATCH_SIZES = {"coco_cd": 4, "waterbirds_seg": 2}
IMAGE_COUNTS = {"coco_cd": 500, "waterbirds_seg": 5322}


def build_adapter(name, dataset, classes):
    method = "tent" if name == "noadapt" else name
    opts = dict(ovss_type="naclip", ovss_backbone="ViT-L/14",
                lr=0.001, classes=classes, device="cuda")
    if method != "watt":
        opts["steps"] = 10
    if method in {"mlmp", "watt"}:
        opts["prompt_dir"] = str(UPSTREAM / "prompts.yaml")
    if method == "mlmp":
        opts.update(vision_outputs=VISION_OUTPUTS, alpha_cls=1.)
    if method == "watt":
        opts.update(watt_l=2, watt_m=5)

    adapter_class = METHOD_CLASSES[method]
    vectorized = dataset == "waterbirds_seg" and method in {"watt", "clipartt"}
    if vectorized:
        from baseline_fast.clipartt import CLIPARTT
        from baseline_fast.watt import WATT

        parity = json.loads((OUT / "gather_parity.json").read_text())
        assert parity[method]["losses_parameters_dense_logits_identical"]
        adapter_class = {"watt": WATT, "clipartt": CLIPARTT}[method]

    adapter = adapter_class(**opts)
    verified_sizes = set()
    if method == "clipartt":
        from clipartt_text import cache_frozen_prompts

        verified_sizes = cache_frozen_prompts(adapter)
    return adapter, vectorized, verified_sizes


def trial(dataset, name, seed, samples, classes):
    set_global_seeds(seed)
    adapter, vectorized, verified_sizes = build_adapter(name, dataset, classes)
    batch_size = BATCH_SIZES[dataset]
    batches = DataLoader(samples, batch_size=batch_size, shuffle=True,
                         num_workers=2, collate_fn=trace_collate)
    metrics = SegmentationMetrics(len(classes))
    count = 0
    start = time.perf_counter()
    for data in batches:
        images = data["img_patches"].cuda()
        assert len(images) == len(data["gt"]), "This protocol expects one 224×224 patch per image"
        adapter.reset()
        if name != "noadapt":
            losses = adapter.adapt(images)
            if not np.isfinite(losses).all():
                raise ValueError(f"Nonfinite losses in {dataset}/{name}/{seed}")
        predictions = adapter.evaluate(images)
        for logits, target in zip(predictions, data["gt"], strict=True):
            metrics.update(logits.softmax(0).argmax(0), target[0])
        count += len(data["gt"])
        if count % 400 == 0:
            print(dataset, name, seed, count, flush=True)

    assert count == IMAGE_COUNTS[dataset]
    steps = 0 if name == "noadapt" else 10
    if name == "watt":
        steps = adapter.l * adapter.m * len(adapter.prompt_templates)
    result = dict(dataset=dataset, method=name, seed=seed, images=count,
                  batch_size=batch_size, steps=steps, lr=0.001,
                  preprocessing="TRACE released Pillow", vectorized_prompt_lookup=vectorized,
                  duration=time.perf_counter()-start, scores=metrics.compute())
    if name == "clipartt":
        result["frozen_text_verified_batch_sizes"] = sorted(verified_sizes)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=BATCH_SIZES)
    parser.add_argument("name", choices=["noadapt", *METHOD_CLASSES])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(2)
    cfg = best_config(args.dataset, ROOT / "data")
    cfg["batch_size"] = BATCH_SIZES[args.dataset]
    loader, vocab = prepare_data(cfg, workers=0)
    assert len(loader.dataset) == IMAGE_COUNTS[args.dataset]
    dest = OUT / "local_baselines" / args.dataset / args.name
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for seed in args.seeds:
            path = dest / f"seed{seed}.json"
            if path.exists():
                saved = json.loads(path.read_text())
                assert (saved["dataset"], saved["method"], saved["seed"], saved["images"]) == (
                    args.dataset, args.name, seed, IMAGE_COUNTS[args.dataset]
                )
                continue
            result = trial(args.dataset, args.name, seed, loader.dataset, vocab.classes)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2) + "\n")
            tmp.replace(path)
            print(result, flush=True)


if __name__ == "__main__":
    main()
