"""Fused candidate and objective calculations for the reduced-budget study."""

from collections import defaultdict
from pathlib import Path
from time import perf_counter
import json
import sys

import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F

import shared_views
from shared_views import ControlledTRACE, SharedViewsTRACE, evaluate, partitions
from trace_ovss.method.trace.constants import EPS

OUT = Path(__file__).resolve().parent
PILOT_SEED = 20261201
PILOT_EPISODES = 36


def fast_candidates(model, probabilities, predictions, valid_mask, image_ids):
    """Move the winning class and its confidence to CPU once per batch."""
    batch, _, height, width = probabilities.shape
    shape = (batch, height, width)
    winning = probabilities.gather(1, predictions[:, None])[:, 0].cpu().numpy()
    predictions = predictions.cpu().numpy()
    valid = torch.as_tensor(valid_mask).cpu().numpy() if valid_mask is not None else np.ones(shape, bool)
    ids = torch.as_tensor(image_ids).cpu().tolist() if image_ids is not None else range(batch)
    assert len(ids) == batch

    by_image = defaultdict(list)
    for patch, (prediction, keep) in enumerate(zip(predictions, valid, strict=True)):
        for label in np.unique(prediction[keep]):
            components, count = ndimage.label((prediction == label) & keep)
            sizes = np.bincount(components.ravel(), minlength=count + 1)
            totals = np.bincount(components.ravel(), weights=winning[patch].ravel(), minlength=count + 1)
            for index in range(1, count + 1):
                row = dict(batch_idx=patch, image_idx=ids[patch], class_idx=int(label),
                           class_name=model.classes[label], role=model.class_roles[label],
                           region=components == index, area=int(sizes[index]),
                           confidence=float(totals[index] / sizes[index]), component_idx=index)
                by_image[ids[patch]].append(row)

    def sort_key(row):
        return -row["confidence"], -row["area"], row["class_idx"], row["component_idx"]

    all_candidates, selected = [], []
    for image in sorted(by_image):
        rows = by_image[image]
        rows.sort(key=sort_key)
        close = set()
        for index, (left, right) in enumerate(zip(rows, rows[1:])):
            # Use the reference float32 reduction where rounding can change order.
            if abs(left["confidence"] - right["confidence"]) < 5e-7:
                close.update((index, index + 1))
        for index in sorted(close):
            row = rows[index]
            mask = torch.as_tensor(row["region"], device=probabilities.device)
            row["confidence"] = probabilities[row["batch_idx"], row["class_idx"]][mask].mean().item()
        rows.sort(key=sort_key)
        selected.extend(rows[:model.trace_max_regions])
        all_candidates.extend(rows)
    model.last_candidate_proposals = all_candidates if model.record_candidate_proposals else []
    return selected


def packed_weights(stats, shape, device):
    """Precompute the coefficient on each token in the regional objective."""
    weights = np.zeros(shape, dtype=np.float32)
    denominator = sum(row["reliability"] for row in stats if row["reliability"] > EPS)
    for row in stats:
        weight = row["reliability"]
        if weight > EPS:
            coefficients = weights[row["batch_idx"]]
            coefficients[row["region"]] += weight / (denominator * row["area"])
    return torch.as_tensor(weights, device=device)


def packed_loss(entropy, weights):
    if entropy.ndim == 4:
        entropy = entropy.mean(dim=0)
    return (entropy * weights).sum()


class PackedTRACE(ControlledTRACE):
    def collect_trace_candidates(self, probabilities, predictions, valid_mask=None, image_ids=None):
        return fast_candidates(self, probabilities, predictions, valid_mask, image_ids)

    def probe_groups(self, candidates):
        if assignment == "shared":
            return list(partitions(candidates))
        return [(row["batch_idx"], row["region"], [index]) for index, row in enumerate(candidates)]

    @torch.no_grad()
    def evaluate_trace_views(self, images, probabilities, candidates):
        if self.arm != "quality":
            return super().evaluate_trace_views(images, probabilities, candidates)
        self.coverage(candidates)
        groups = self.probe_groups(candidates)
        owners = np.empty(len(candidates), dtype=np.int64)
        for group, (_, _, members) in enumerate(groups):
            owners[members] = group

        device = images.device
        patches = torch.as_tensor([patch for patch, _, _ in groups], device=device)
        masks = torch.as_tensor(np.stack([mask for _, mask, _ in groups]), device=device)
        masks = F.interpolate(masks[:, None].to(images.dtype), size=images.shape[-2:], mode="nearest")
        weak = self.make_trace_weak_image(images)
        shifted = self.make_trace_counterfactual_background(images)
        retained = images[patches] * masks
        outside = 1.0 - masks
        views = torch.stack(
            (retained + weak[patches] * outside, retained + shifted[patches] * outside), dim=1,
        ).flatten(0, 1)
        keys = list(range(len(views)))
        self.last_probe_views = len(keys)
        outputs = self._forward_trace_view_batches(views.split(1), keys)
        prob = torch.stack([outputs[key] for key in keys]).softmax(dim=1)
        indices = torch.as_tensor(2 * owners[:, None] + np.arange(2), device=device)
        labels = torch.as_tensor([row["class_idx"] for row in candidates], device=device)
        regions = torch.as_tensor(np.stack([row["region"] for row in candidates]), device=device)
        totals = (prob[indices, labels[:, None]] * regions[:, None]).sum(dim=(-2, -1))
        sizes = torch.as_tensor([row["area"] for row in candidates], device=device)
        readout = (totals / sizes[:, None]).tolist()
        return [
            dict(row, reliability=min(weak_support, shift_support),
                 target_support=weak_support, counterfactual_support=shift_support)
            for row, (weak_support, shift_support) in zip(candidates, readout, strict=True)
        ]

    def adapt(self, images, valid_mask=None, image_ids=None):
        assert not self.cls_entropy_weight and not self.runtime
        self.reset()
        terms = self.estimate_trace_reliability(images, valid_mask, image_ids)["region_terms"]
        if not terms:
            return []

        grid = self.last_candidate_stats[0]["region"].shape
        weights = packed_weights(self.last_candidate_stats, (len(images), *grid), images.device)
        losses = []
        for _ in range(self.steps):
            logits = torch.nan_to_num(self.forward_adapt_logits(images).float(),
                                      nan=0.0, posinf=1e4, neginf=-1e4)
            entropy = torch.nan_to_num(self.trace_softmax_entropy(logits),
                                       nan=0.0, posinf=0.0, neginf=0.0)
            loss = packed_loss(entropy, weights)
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            losses.append(loss.detach())
        return torch.stack(losses).tolist()


def choose_episodes(original, cohort):
    def select(args, ds, cfg):
        assert args.dataset == "coco_object" and args.episode_seed is None
        assert args.sample_episodes is None and cfg["batch_size"] == 14
        episodes = original(args, ds, cfg)
        picked = set(np.random.default_rng(PILOT_SEED).choice(len(episodes), size=PILOT_EPISODES, replace=False))
        return [items for i, items in enumerate(episodes) if (i in picked) == (cohort == "pilot")]
    return select


def shape_profile(model):
    """Synchronized time attribution in a diagnostic run only."""
    totals = defaultdict(list)
    for name in ("reset", "collect_trace_candidates", "evaluate_trace_views",
                 "estimate_trace_reliability", "forward_adapt_logits", "adapt"):
        method = getattr(model, name)
        def timed(*args, _name=name, _method=method, **kwargs):
            torch.cuda.synchronize()
            start = perf_counter()
            value = _method(*args, **kwargs)
            torch.cuda.synchronize()
            totals[_name].append(perf_counter() - start)
            return value
        setattr(model, name, timed)
    return totals


if __name__ == "__main__":
    assignment, implementation, cohort = sys.argv[1:4]
    del sys.argv[1:4]
    assert assignment in {"shared", "exact", "baseline"}
    assert implementation in {"reference", "packed"}
    assert cohort in {"pilot", "holdout"}
    profile = "--profile" in sys.argv
    if profile:
        sys.argv.remove("--profile")
    args = evaluate.parse_args()
    assert not (profile and args.transitions)
    assert (args.arm == "mlmp") == (assignment == "baseline")
    original_build = evaluate.build_model
    attribution = {}

    def build(options, cfg, classes, roles):
        model, params = original_build(options, cfg, classes, roles)
        config = dict(params, diagnostic_assignment=assignment, implementation=implementation,
                      cohort=cohort, pilot_seed=PILOT_SEED, pilot_episodes=PILOT_EPISODES, profile=profile)
        if profile:
            attribution.update(shape_profile(model))
        return model, config

    shared_views.MODE = assignment
    evaluate.build_model = build
    evaluate.episodes_for = choose_episodes(evaluate.episodes_for, cohort)
    evaluate.ControlledTRACE = PackedTRACE if implementation == "packed" else SharedViewsTRACE
    evaluate.OUT = OUT / "latency_study"
    evaluate.run(args)
    if attribution:
        destination = evaluate.OUT / args.name / args.arm / "profile.json"
        destination.write_text(json.dumps(attribution, indent=2) + "\n")
