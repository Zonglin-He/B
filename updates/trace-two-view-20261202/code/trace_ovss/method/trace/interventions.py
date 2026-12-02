"""Candidate-specific soft interventions and batched model evaluation."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .constants import (
    BLUR_KERNEL,
    COUNTERFACTUAL_CONTRAST,
    DEFAULT_TRACE_RELIABILITY,
    TRACE_ROLES,
)
from .reliability import ReliabilityScore, trace_reliability


def trace_view_types(role: str, mode: str = "three-view") -> tuple[str, ...]:
    """Return the intervention views required by one semantic role."""

    if role not in TRACE_ROLES:
        raise ValueError(f"Unknown TRACE class role: {role}")
    if role == "thing" and mode == "three-view":
        return ("target", "residual", "counterfactual")
    return ("target", "counterfactual")


class TraceInterventionMixin:
    """Build per-candidate views and evaluate them in bounded batches."""

    trace_reliability_mode = DEFAULT_TRACE_RELIABILITY

    @torch.no_grad()
    def evaluate_trace_views(self, images, original_probs, candidates):
        views = []
        view_index = []
        weak_images = {}
        counterfactual_images = {}
        mode = self.trace_reliability_mode

        for candidate_idx, candidate in enumerate(candidates):
            batch_idx = candidate["batch_idx"]
            region = torch.from_numpy(candidate["region"]).to(
                device=images.device,
                dtype=images.dtype,
            )
            region = region.view(1, 1, *candidate["region"].shape)
            input_mask = F.interpolate(
                region,
                size=images.shape[-2:],
                mode="nearest",
            )
            image = images[batch_idx : batch_idx + 1]
            if batch_idx not in weak_images:
                weak_images[batch_idx] = self.make_trace_weak_image(image)
                counterfactual_images[
                    batch_idx
                ] = self.make_trace_counterfactual_background(image)
            weak = weak_images[batch_idx]
            counterfactual = counterfactual_images[batch_idx]

            for intervention in trace_view_types(candidate["role"], mode):
                if intervention == "target":
                    view = image * input_mask + weak * (1.0 - input_mask)
                elif intervention == "residual":
                    view = image * (1.0 - input_mask) + weak * input_mask
                else:
                    view = image * input_mask + counterfactual * (1.0 - input_mask)
                views.append(view)
                view_index.append((candidate_idx, intervention))

        logits_by_key = self._forward_trace_view_batches(views, view_index)
        stats = []
        for candidate_idx, candidate in enumerate(candidates):
            batch_idx = candidate["batch_idx"]
            class_idx = candidate["class_idx"]
            region_mask = torch.from_numpy(candidate["region"]).to(
                device=images.device,
                dtype=torch.bool,
            )

            target = logits_by_key[(candidate_idx, "target")].softmax(dim=0)
            counterfactual = logits_by_key[
                (candidate_idx, "counterfactual")
            ].softmax(dim=0)
            target_tokens = target[class_idx][region_mask]
            counterfactual_tokens = counterfactual[class_idx][region_mask]
            target_mean = target_tokens.mean()
            counterfactual_mean = counterfactual_tokens.mean()
            if mode == "two-view-aligned":
                quality = torch.minimum(target_tokens, counterfactual_tokens).mean()
            else:
                quality = torch.minimum(target_mean, counterfactual_mean)
            target_support, counterfactual_support, quality = torch.stack(
                (target_mean, counterfactual_mean, quality)
            ).tolist()

            residual_support = None
            if mode == "three-view" and candidate["role"] == "thing":
                residual_probs = logits_by_key[
                    (candidate_idx, "residual")
                ].softmax(dim=0)
                residual_support = float(
                    residual_probs[class_idx][region_mask].mean().item()
                )

            if mode == "three-view":
                score = trace_reliability(
                    target_support,
                    counterfactual_support,
                    residual_support,
                    candidate["role"],
                )
            else:
                score = ReliabilityScore(quality, 0.0, quality)
            stats.append(
                {
                    **candidate,
                    "original_support": float(
                        original_probs[batch_idx, class_idx][region_mask]
                        .mean()
                        .item()
                    ),
                    "target_support": target_support,
                    "residual_support": residual_support,
                    "counterfactual_support": counterfactual_support,
                    "quality": score.quality,
                    "dominance": score.dominance,
                    "reliability": score.reliability,
                }
            )
        return stats

    def _forward_trace_view_batches(self, views, view_index):
        logits_by_key = {}
        effective_batch_size = max(1, int(self.trace_view_batch_size))
        start = 0
        while start < len(views):
            chunk_views = views[start : start + effective_batch_size]
            chunk = torch.cat(chunk_views, dim=0)
            try:
                logits = self.forward_eval_logits(
                    chunk,
                    interpolate=False,
                    save_weights=False,
                ).detach()
            except torch.cuda.OutOfMemoryError:
                del chunk
                if effective_batch_size == 1:
                    raise
                torch.cuda.empty_cache()
                effective_batch_size = max(1, effective_batch_size // 2)
                continue

            logits = torch.nan_to_num(
                logits.float(),
                nan=0.0,
                posinf=1e4,
                neginf=-1e4,
            )
            for offset, logits_item in enumerate(logits):
                logits_by_key[view_index[start + offset]] = logits_item
            start += len(chunk_views)

        self.last_trace_view_batch_size = effective_batch_size
        return logits_by_key

    def make_trace_weak_image(self, image):
        pixels = image * self._std + self._mean
        gray = (
            0.2989 * pixels[:, 0:1]
            + 0.5870 * pixels[:, 1:2]
            + 0.1140 * pixels[:, 2:3]
        ).repeat(1, 3, 1, 1)
        weak = F.avg_pool2d(
            gray,
            kernel_size=BLUR_KERNEL,
            stride=1,
            padding=BLUR_KERNEL // 2,
        )
        return (weak - self._mean) / self._std

    def make_trace_counterfactual_background(self, image):
        pixels = image * self._std + self._mean
        spatial_mean = pixels.mean(dim=(2, 3), keepdim=True)
        low_contrast = (
            (pixels - spatial_mean) * COUNTERFACTUAL_CONTRAST + spatial_mean
        )
        shifted = torch.stack(
            (low_contrast[:, 1], low_contrast[:, 2], low_contrast[:, 0]),
            dim=1,
        )
        shifted = shifted.clamp(0.0, 255.0)
        return (shifted - self._mean) / self._std
