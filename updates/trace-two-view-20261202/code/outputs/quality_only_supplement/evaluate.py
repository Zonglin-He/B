"""Paired TRACE experiments and benchmark controls on fixed evaluation episodes."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.nn import functional as F
from torch.utils.data import DataLoader

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
UPSTREAM = OUT.parent / "mlmp_comparison/upstream"
TRACE_SOURCE = OUT.parent / "quality_only_table1/source"
sys.path[:0] = [str(TRACE_SOURCE), str(UPSTREAM), str(UPSTREAM.parent / "compat")]
from trace_ovss.cli import build_patch_image_ids, build_patch_valid_mask, collapse_class_extensions, set_global_seed
from trace_ovss.configs import VISION_OUTPUTS, best_config
from trace_ovss.data import prepare_data
from trace_ovss.data.datasets import trace_collate
from trace_ovss.data.roles import class_roles_for, extend_class_roles
from trace_ovss.evaluation import SegmentationMetrics, aggregate_patch_logits
from controls import ControlledTRACE
assert Path(sys.modules["trace_ovss"].__file__).resolve().is_relative_to(TRACE_SOURCE)

ARMS = ("quality", "three", "quality_small_k", "uniform", "confidence", "target", "context",
        "plpd", "plpd_exp", "sham", "noise", "mask", "color", "mlmp", "tent", "tpt", "frozen")
COUNTS = dict(voc20=1449, voc21=1449, pc59=5105, pc60=5105, coco_object=5000,
              coco_stuff=5000, coco_cd=500, waterbirds_seg=2568)


def atomic_json(path, value):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")
    os.replace(temp, path)


def setup_data(args):
    cfg = best_config(args.dataset, ROOT / "data")
    if args.dataset == "coco_object":
        cfg["data_dir"] = ROOT / "data/coco_mlmp"
    if args.dataset in {"pc59", "pc60"} and args.split == "paper":
        cfg["data_dir"] = OUT.parent / "paper_0728/context_fallback"
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    loader, vocab = prepare_data(cfg, workers=0)
    ds, groups = loader.dataset, {}
    if args.dataset == "waterbirds_seg":
        image_root = Path(cfg["data_dir"]) / "images"
        with (image_root / "metadata.csv").open() as stream:
            heldout = [r for r in csv.DictReader(stream) if r["split"] == "2"]
        groups = {str(image_root / r["img_filename"]): str(r["group_id"]) for r in heldout}
        ds.samples = [p for p in ds.samples if str(p[0]) in groups]
        assert {str(p[0]) for p in ds.samples} == groups.keys()
    elif args.dataset == "coco_cd":
        root = Path(cfg["data_dir"])
        rows = json.loads((root/"annotations/instances_test_balanced.json").read_text())["images"]
        groups = {str(root/"images"/r["file_name"]): str(r["group_id"]) for r in rows}
        assert len(groups) == 500
        assert {str(p[0]) for p in ds.samples} == groups.keys()
    assert len(ds) == COUNTS[args.dataset]
    if args.cohort == "voc_train_calibration":
        assert args.dataset == "voc21"
        previous = {img.stem for img, _ in ds.samples}
        root = Path(cfg["data_dir"])
        train_ids = sorted((root/"ImageSets/Segmentation/train.txt").read_text().split())
        assert len(set(train_ids)) == len(train_ids) and not previous.intersection(train_ids)
        ds.samples = [(root/"JPEGImages"/f"{stem}.jpg", root/"SegmentationClass"/f"{stem}.png")
                      for stem in train_ids]
        assert all(im.is_file() and gt.is_file() for im, gt in ds.samples)
    mapping = tuple(vocab.extension_to_class) if cfg["class_extensions"] else None
    role = class_roles_for(cfg["dataset"], vocab.classes)
    classes = tuple(vocab.classes)
    if mapping:
        classes = tuple(vocab.extensions)
        if args.dataset == "coco_object":
            keep = [i for i, (query, label) in enumerate(zip(classes, mapping, strict=True))
                    if (query, label) != ("bed", 0)]
            assert len(keep) == len(classes) - 1
            classes = tuple(classes[i] for i in keep)
            mapping = tuple(mapping[i] for i in keep)
        role = extend_class_roles(role, mapping)
    return cfg, ds, tuple(vocab.classes), classes, role, mapping, groups


def episodes_for(args, ds, cfg):
    order = np.arange(len(ds))
    if args.episode_seed is not None:
        order = np.random.default_rng(args.episode_seed).permutation(order)
    bs = cfg["batch_size"]
    episodes = [order[i:i+bs].tolist() for i in range(0, len(order), bs)]
    if args.cohort in {"cd_calibration", "cd_evaluation"}:
        assert args.dataset == "coco_cd" and bs == 4 and args.sample_episodes is None
        selection = np.random.default_rng(61127).permutation(len(episodes))
        selected = selection[:25] if args.cohort == "cd_calibration" else selection[25:89]
        episodes = [episodes[i] for i in sorted(selected)]
    if args.sample_episodes:
        eligible = list(range(len(episodes)))
        chosen = np.random.default_rng(20261201).choice(eligible, size=args.sample_episodes, replace=False)
        episodes = [episodes[i] for i in sorted(chosen)]
    if args.smoke:
        episodes = episodes[:1]
    return episodes


def build_model(args, cfg, classes, roles):
    layers = VISION_OUTPUTS if args.backbone == "ViT-L/14" else tuple(range(-1, -13, -1))
    if args.arm in {"mlmp", "tent", "tpt"}:
        from adapt import METHOD_CLASSES
        params = dict(ovss_type="naclip", ovss_backbone=args.backbone,
                      lr=args.lr or 0.001, steps=args.steps or 10, classes=classes, device="cuda")
        if args.arm == "mlmp":
            params.update(vision_outputs=layers, alpha_cls=1., prompt_dir=str(UPSTREAM/"prompts.yaml"))
        return METHOD_CLASSES[args.arm](**params), params | {"vision_outputs": list(layers)}

    budget = min(8 if args.dataset != "coco_cd" else 2, cfg["trace_max_regions"])
    k = args.max_regions or (budget if args.arm == "quality_small_k" else cfg["trace_max_regions"])
    params = dict(backbone=args.backbone, lr=args.lr or cfg["lr"], steps=args.steps or cfg["steps"],
                  trace_max_regions=k, trace_view_batch_size=cfg["trace_view_batch_size"],
                  vision_outputs=layers, cls_entropy_weight=0,
                  trace_reliability_mode="three-view" if args.arm=="three" else "two-view", device="cuda")
    return ControlledTRACE(args.arm, classes=classes, class_roles=roles, **params), params


def predictions(logits, data, cfg, mapping):
    meta = data["meta"]
    grids = aggregate_patch_logits(logits, meta["patch_grid_shape"], meta["img_shape"], cfg["patch_size"], cfg["patch_stride"])
    for grid in grids:
        probs = grid.float().softmax(0)
        if mapping:
            probs = collapse_class_extensions(probs, mapping)
        yield probs.argmax(0).cpu()


def tensor_counts(meter):
    return [meter.intersection.long().tolist(), meter.union.long().tolist()]


class CorruptionDataset:
    """Regenerate normalized patches after a fixed RGB edit before resize."""

    def __init__(self, dataset, corruption):
        self.dataset = dataset
        self.corruption = corruption

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        from trace_ovss.data.datasets import CLIP_MEAN, CLIP_STD

        item = self.dataset[index]
        image_path = self.dataset.samples[index][0]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        shape = (image.height, image.width)
        corruption, severity = self.corruption.split("-")
        severity = int(severity)
        if corruption == "blur":
            image = image.filter(ImageFilter.GaussianBlur({1: 1.0, 3: 3.0}[severity]))
        else:
            rgb = np.asarray(image, dtype=np.float32)
            if corruption == "noise":
                key = hashlib.sha256(image_path.name.encode()).digest()[:8]
                rng = np.random.default_rng(int.from_bytes(key, "little"))
                rgb += rng.standard_normal(rgb.shape, dtype=np.float32) * {1: 8, 3: 24}[severity]
            else:
                mean = rgb.mean(axis=(0, 1), keepdims=True)
                rgb = mean + (rgb - mean) * {1: 0.8, 3: 0.4}[severity]
            image = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
        resized = image.resize(self.dataset._target_size(shape), Image.Resampling.BILINEAR)
        rgb_tensor = torch.from_numpy(np.asarray(resized).copy()).permute(2, 0, 1).float()
        patches, grid = self.dataset._patchify((rgb_tensor - CLIP_MEAN) / CLIP_STD)
        assert grid == item["meta"]["patch_grid_shape"]
        item["img_patches"] = patches
        item["img"] = (rgb_tensor - CLIP_MEAN) / CLIP_STD
        return item


def audit_candidates(stats, actual_ids, before, after, labels, mapping, classes):
    """Offline token-grid label transitions on the same frozen candidate masks."""
    first = [None] * len(actual_ids)
    records = []
    for region in stats:
        patch, image = region["batch_idx"], region["image_idx"]
        assert patch == image, "Candidate audit assumes one model patch per image"
        grid = region["region"]
        label = region["class_idx"]
        if mapping:
            label = mapping[label]
        if first[image] is None:
            tensors = torch.stack([before[image], after[image], labels[image][0]])
            first[image] = F.interpolate(tensors[None].float(), size=grid.shape, mode="nearest")[0].numpy()
        base, adapted, truth = first[image][:, grid]
        valid = (truth >= 0) & (truth < classes)
        if not valid.any():
            continue
        base, adapted, truth = base[valid], adapted[valid], truth[valid]
        correct = base == truth
        new = adapted == truth
        records.append(dict(image=actual_ids[image], cls=label, area=region["area"],
                            kappa=region["confidence"], weight=region["reliability"],
                            initial_correct=int(correct.sum()), n_valid=int(len(truth)),
                            correct_to_wrong=int((correct & ~new).sum()),
                            wrong_to_correct=int((~correct & new).sum())))
    return records


def run(args, *, episode_details=None):
    torch.set_num_threads(2)
    set_global_seed(0)
    cfg, ds, vocabulary, classes, roles, mapping, groups = setup_data(args)
    episodes = episodes_for(args, ds, cfg)
    paths = [[str(ds.samples[i][0]) for i in episode] for episode in episodes]
    dest = OUT / args.name / args.arm
    dest.mkdir(parents=True, exist_ok=True)
    protocol = dict(dataset=args.dataset, arm=args.arm, name=args.name, backbone=args.backbone,
                    split=args.split, episode_seed=args.episode_seed, sample_episodes=args.sample_episodes,
                    dataset_config=cfg, transitions=args.transitions, vocabulary=vocabulary, queries=classes,
                    order_sha256=hashlib.sha256(json.dumps(paths).encode()).hexdigest(), images=sum(map(len, paths)))
    if args.corruption:
        protocol["corruption"] = args.corruption
    if args.cohort:
        protocol["cohort"] = args.cohort
    if args.audit_candidates:
        assert args.transitions and args.arm == "quality"
        protocol["candidate_audit"] = True
    model, actual = build_model(args, cfg, classes, roles)
    protocol["method_config"] = {k:v for k,v in actual.items() if k!="classes"}
    if (dest/"protocol.json").exists():
        protocol_old = json.loads((dest/"protocol.json").read_text())
        assert protocol_old == json.loads(json.dumps(protocol, default=str)), "Run directory has different protocol"
        if (dest/"result.json").exists():
            return
    atomic_json(dest/"protocol.json", protocol)
    if args.transitions:
        assert isinstance(model, ControlledTRACE), "Transitions require common frozen TRACE inference"
    batch_dataset = CorruptionDataset(ds, args.corruption) if args.corruption else ds
    batches = DataLoader(batch_dataset, batch_sampler=episodes, num_workers=2, collate_fn=trace_collate,
                         pin_memory=True)
    counts = Counter()
    recorded = []
    calls = Counter()
    def count_visual(module, inputs):
        calls.update(calls=1, inputs=len(inputs[0]))
    hook = model.model.visual.conv1.register_forward_pre_hook(count_visual)
    with (dest/"episodes.jsonl").open("w") as stream:
        for episode, (data, expected) in enumerate(zip(batches, paths, strict=True)):
            actual_ids = data["meta"]["img_path"]
            assert expected == actual_ids
            x = data["img_patches"].cuda(non_blocking=True)
            if args.transitions:
                model.reset()
                before = list(predictions(model.evaluate(x), data, cfg, mapping))
            else:
                before = [None] * len(actual_ids)
            calls.clear()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            if args.arm == "frozen":
                model.reset()
                losses = []
            elif isinstance(model, ControlledTRACE):
                valid = build_patch_valid_mask(data["meta"], cfg["patch_size"], cfg["patch_stride"], x.device)
                ids = build_patch_image_ids(data["meta"], x.device)
                losses = model.adapt(x, valid_mask=valid, image_ids=ids)
            else:
                losses = model.adapt(x)
            assert np.isfinite(losses).all(), (episode, losses)
            torch.cuda.synchronize()
            adapted = time.perf_counter()
            prediction = list(predictions(model.evaluate(x), data, cfg, mapping))
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated() / 2**20
            size = len(actual_ids)
            counts["images"] += size
            views = getattr(model, "last_probe_views", 0)
            group_meters = {}
            group_errors = {}
            meter = SegmentationMetrics(len(vocabulary))
            transition_counts = Counter()
            for ident, pred, truth, baseline in zip(actual_ids, prediction, data["gt"], before, strict=True):
                truth = truth[0]
                meter.update(pred, truth)
                group = groups.get(ident)
                if group is not None:
                    group_meters.setdefault(group, SegmentationMetrics(len(vocabulary))).update(pred, truth)
                    foreground = (truth == 1) | (truth == 2)
                    flipped = foreground & (pred != 0) & (pred != truth)
                    group_errors.setdefault(group, Counter()).update(
                        foreground=int(foreground.sum()), identity_flip=int(flipped.sum()),
                        missing_foreground=int((foreground & (pred == 0)).sum()))
                if baseline is not None:
                    valid = (truth >= 0) & (truth < len(vocabulary))
                    was = (baseline == truth) & valid
                    now = (pred == truth) & valid
                    transition_counts.update(
                        initial_correct=int(was.sum()), initial_wrong=int((~was & valid).sum()),
                        correct_to_wrong=int((was & ~now).sum()), wrong_to_correct=int((~was & now & valid).sum()))
            row = dict(images=actual_ids, counts=tensor_counts(meter), transitions=dict(transition_counts),
                       groups={g:tensor_counts(m) for g,m in group_meters.items()},
                       group_errors={g:dict(v) for g,v in group_errors.items()},
                       group_images=dict(Counter(groups[i] for i in actual_ids if i in groups)),
                       seconds=elapsed, adaptation_seconds=adapted-started, peak_mib=peak,
                       visual_calls=calls["calls"], visual_inputs=calls["inputs"], diagnostics=views,
                       selected_candidates=len(getattr(model,"last_candidate_stats",[])),
                       sham_eligible=getattr(model,"last_sham_eligible",0), steps=len(losses))
            if isinstance(model, ControlledTRACE) and args.transitions:
                stats = model.last_candidate_stats
                signatures = [(s["batch_idx"], s["class_idx"], s["component_idx"], s["area"]) for s in stats]
                row["candidate_sha256"] = hashlib.sha256(repr(signatures).encode()).hexdigest()
                row["weights"] = [s["reliability"] for s in stats]
            if args.audit_candidates:
                row["candidates"] = audit_candidates(stats, actual_ids, before, prediction,
                                                     data["gt"], mapping, len(vocabulary))
            if episode_details is not None:
                row.update(episode_details(model))
            recorded.append(row)
            print(json.dumps(row), file=stream, flush=True)
            if episode % 10 == 0:
                print(args.name, args.arm, episode + 1, len(episodes), flush=True)
    hook.remove()
    from summarize import summarize_cell
    result = summarize_cell(protocol, recorded)
    atomic_json(dest/"result.json", result)
    print(result, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("dataset", choices=COUNTS)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--split", choices=["official", "paper"], default="official")
    p.add_argument("--backbone", default="ViT-L/14")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--episode-seed", type=int)
    p.add_argument("--sample-episodes", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--max-regions", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--transitions", action="store_true")
    p.add_argument("--audit-candidates", action="store_true")
    p.add_argument("--corruption", choices=[f"{op}-{level}" for op in ("noise", "blur", "contrast") for level in (1, 3)])
    p.add_argument("--cohort", choices=("voc_train_calibration", "cd_calibration", "cd_evaluation"))
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
