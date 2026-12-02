"""Compare scores from different view assignments on identical candidates."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import numpy as np
from scipy.stats import spearmanr
import torch

from group_budget import FixedGroupsTRACE
from prepare_coco_budget_data import TARGET
from trace_ovss.method.trace.constants import EPS
import budget_views as packed

OUT = Path(__file__).resolve().parent
EVALUATE = packed.evaluate
MODES = {"separate": -1, "legacy": -1, "one": 1, "two": 2, "three": 3}


def weights(q):
    q = np.where(q > EPS, q, 0)
    assert q.sum() > 0
    return q / q.sum()


def check_partition(candidates, groups):
    protected = np.full(len(candidates), np.nan)
    for patch, union, members in groups:
        assert all(candidates[i]["batch_idx"] == patch for i in members)
        assert np.isnan(protected[members]).all()
        masks = np.stack([candidates[i]["region"] for i in members])
        assert (masks.sum(axis=0) <= 1).all()
        assert np.array_equal(union, masks.any(axis=0))
        protected[members] = union.mean() - masks.mean(axis=(1, 2))
    assert np.isfinite(protected).all()
    assert (protected >= 0).all()
    return protected


def candidate_coverage(proposals, selected, score_tail, cap):
    by_image = defaultdict(list)
    for row in proposals:
        by_image[row["image_idx"]].append(row)
    tail = [row for candidates in by_image.values() for row in candidates[cap:2 * cap]]
    selected_q, tail_q = defaultdict(list), defaultdict(list)
    for row in selected:
        selected_q[row["image_idx"]].append(row["reliability"])
    for row in score_tail(tail):
        tail_q[row["image_idx"]].append(row["reliability"])
    images = len(by_image)
    replace = 0
    for image, scores in selected_q.items():
        union = [(q, False) for q in scores] + [(q, True) for q in tail_q[image]]
        replace += sum(from_tail for _, from_tail in sorted(union, key=lambda v: -v[0])[:cap])
    return dict(proposals_per_image=len(proposals) / images, selected_per_image=len(selected) / images,
                comparison_band_per_image=len(tail) / images,
                q_rank_replacements_per_image=replace / images,
                candidate_fraction=len(selected) / len(proposals),
                token_fraction=sum(row["area"] for row in selected) / sum(row["area"] for row in proposals))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=40)
    args = parser.parse_args()
    assert 1 <= args.episodes <= 40
    torch.set_num_threads(2)
    EVALUATE.set_global_seed(0)
    options = SimpleNamespace(dataset="coco_object", split="official", batch_size=14, cohort=None,
                              backbone="ViT-L/14", arm="quality", steps=4, lr=.006, max_regions=12)
    cfg, dataset, _, classes, roles, mapping, _ = EVALUATE.setup_data(options)
    manifest_bytes = (TARGET / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    dataset.samples = [(TARGET / "images/train2017" / row["image"],
                        TARGET / "annotations/train2017" / row["mask"]) for row in manifest["pairs"]]
    assert len(dataset) == 560
    batches = EVALUATE.DataLoader(dataset, num_workers=2, collate_fn=EVALUATE.trace_collate,
                                  pin_memory=True, batch_sampler=[range(i * 14, (i + 1) * 14)
                                                                for i in range(args.episodes)])
    EVALUATE.ControlledTRACE = FixedGroupsTRACE
    model, _ = EVALUATE.build_model(options, cfg, classes, roles)
    model.class_weighting = "pooled"
    model.canonical = mapping
    model.record_candidate_proposals = True
    audit = {}
    raw_evaluate = model.evaluate_trace_views

    def compare(images, probabilities, candidates):
        num_images = len({row["image_idx"] for row in candidates})
        arrays, scores = {}, {}
        for method, slots in MODES.items():
            packed.assignment = "exact" if method == "separate" else "shared"
            model.group_count = slots
            groups = model.probe_groups(candidates)
            extra = check_partition(candidates, groups)
            raw = raw_evaluate(images, probabilities, candidates)
            q = arrays[method] = np.array([row["reliability"] for row in raw])
            assert (q >= 0).all() and (q <= 1).all()
            assert all(r["region"] is c["region"] for c, r in zip(candidates, raw, strict=True))
            assert model.last_probe_views == 2 * len(groups)
            scores[method] = raw
            audit[method] = dict(probes_per_image=len(groups) * 2 / num_images,
                                 extra_protected_fraction=float(extra.mean()), q_mean=float(q.mean()))
        exact = arrays["separate"]
        confidence = np.array([row["confidence"] for row in candidates])
        arrays["confidence"] = confidence
        audit["confidence"] = dict(probes_per_image=0, extra_protected_fraction=None,
                                   q_mean=float(confidence.mean()))
        for method, q in arrays.items():
            audit[method].update(rank_rho=float(spearmanr(q, exact).statistic),
                                 score_mae=float(np.abs(q - exact).mean()),
                                 weight_l1=float(np.abs(weights(q) - weights(exact)).sum()),
                                 rank_rho_confidence=float(spearmanr(q, confidence).statistic))
        packed.assignment = "exact"
        model.group_count = -1

        def score_tail(rows):
            return raw_evaluate(images, probabilities, rows) if rows else []

        selected = scores["separate"]
        audit["coverage"] = candidate_coverage(model.last_candidate_proposals, selected, score_tail,
                                               options.max_regions)
        return selected

    model.evaluate_trace_views = compare
    episodes = []
    for index, batch in enumerate(batches):
        x = batch["img_patches"].cuda(non_blocking=True)
        valid = EVALUATE.build_patch_valid_mask(batch["meta"], cfg["patch_size"], cfg["patch_stride"], x.device)
        ids = EVALUATE.build_patch_image_ids(batch["meta"], x.device)
        audit.clear()
        model.reset()
        model.estimate_trace_reliability(x, valid, ids)
        episodes.append(dict(episode=index, candidates=len(model.last_candidate_stats), audit=audit.copy()))
        print(f"Audited frozen candidates in episode {index + 1}/{args.episodes}", flush=True)

    rng = np.random.default_rng(27821)
    indices = rng.integers(len(episodes), size=(2000, len(episodes)))
    summary = {}
    for method, fields in episodes[0]["audit"].items():
        summary[method] = {}
        for k, first in fields.items():
            if first is None:
                continue
            values = np.array([row["audit"][method][k] for row in episodes])
            assert np.isfinite(values).all()
            ci = np.quantile(values[indices].mean(axis=1), [.025, .975])
            summary[method][k] = dict(mean=float(values.mean()), lo=ci[0].item(), hi=ci[1].item())
    name = "group_budget_audit" if args.episodes == 40 else f"group_budget_audit_smoke_{args.episodes}"
    protocol = dict(dataset="COCO train2017", backbone=options.backbone, batch_size=options.batch_size,
                    images=options.batch_size * args.episodes, trace_max_regions=options.max_regions,
                    manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest())
    EVALUATE.atomic_json(OUT / f"{name}.json", dict(protocol=protocol, episodes=episodes, summary=summary))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
