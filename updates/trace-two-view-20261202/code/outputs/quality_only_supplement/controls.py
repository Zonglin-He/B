"""Evaluation-only score and view controls for the frozen two-view TRACE method."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from trace_ovss.method.trace import TRACE


class ControlledTRACE(TRACE):
    def __init__(self, arm, **kwargs):
        super().__init__(**kwargs)
        self.arm = arm
        self.last_probe_views = 0
        self.last_sham_eligible = 0

    def coverage(self, candidates):
        self.last_probe_views = 0
        self.last_sham_eligible = 0
        return candidates

    def evaluate_trace_views(self, images, probabilities, candidates):
        self.coverage(candidates)
        if self.arm in {"quality", "three", "quality_small_k", "noise", "mask", "color"}:
            scores = super().evaluate_trace_views(images, probabilities, candidates)
            self.last_probe_views = sum(2 + (self.arm == "three" and row["role"] == "thing") for row in scores)
            return scores
        if self.arm in {"uniform", "confidence"}:
            return [dict(row, reliability=1.0 if self.arm == "uniform" else row["confidence"])
                    for row in candidates]
        return self.evaluate_probe_control(images, probabilities, candidates)

    def make_trace_counterfactual_background(self, image):
        arm = self.arm
        if arm not in {"noise", "mask", "color"}:
            return super().make_trace_counterfactual_background(image)
        pixels = image * self._std + self._mean
        mean = pixels.mean(dim=(2, 3), keepdim=True)
        std = pixels.std(dim=(2, 3), keepdim=True, unbiased=False)
        rng = torch.Generator(device=image.device).manual_seed(20261201)
        if arm == "noise":
            background = mean + 0.35 * std * torch.randn(pixels.shape, generator=rng, device=image.device)
        elif arm == "mask":
            coarse = torch.rand((1, 1, 14, 14), generator=rng, device=image.device) < 0.35
            mask = F.interpolate(coarse.float(), size=pixels.shape[-2:], mode="nearest").bool()
            background = torch.where(mask, mean, pixels)
        else:
            centered = (pixels - mean) / std.clamp_min(1.0)
            background = centered * std[:, [1, 2, 0]] + mean[:, [1, 2, 0]]
        return (background.clamp(0, 255) - self._mean) / self._std

    @staticmethod
    def sham_mask(mask):
        height, width = mask.shape[-2:]
        for dy, dx in ((0, width//2), (height//2, 0), (height//2, width//2),
                       (0, width//3), (height//3, 0)):
            shifted = torch.roll(mask, (dy, dx), (-2, -1))
            if not (shifted & mask).any():
                return shifted, True
        flat = mask.flatten()
        outside = (~flat).nonzero().flatten()
        count = int(flat.sum().item())
        if outside.numel() < count:
            return mask, False
        offset = outside.numel() // 2
        indices = outside.roll(offset)[:count]
        sham = torch.zeros_like(flat)
        sham[indices] = True
        return sham.reshape_as(mask), True

    @torch.no_grad()
    def evaluate_probe_control(self, images, probabilities, candidates):
        arm = self.arm
        views, keys, weak_images, shifted_images = [], [], {}, {}
        for index, row in enumerate(candidates):
            patch_idx = row["batch_idx"]
            image = images[patch_idx:patch_idx+1]
            token_mask = torch.as_tensor(row["region"], device=image.device)
            keep = F.interpolate(token_mask[None, None].float(), size=image.shape[-2:], mode="nearest").bool()
            if arm == "sham":
                protected, eligible = self.sham_mask(token_mask)
                self.last_sham_eligible += eligible
                keep = F.interpolate(protected[None, None].float(), size=image.shape[-2:], mode="nearest").bool()
            if arm in {"target", "plpd", "plpd_exp", "sham"} and patch_idx not in weak_images:
                weak_images[patch_idx] = self.make_trace_weak_image(image)
            if arm in {"context", "sham"} and patch_idx not in shifted_images:
                shifted_images[patch_idx] = self.make_trace_counterfactual_background(image)
            if arm in {"target", "sham"}:
                views.append(torch.where(keep, image, weak_images[patch_idx]))
                keys.append((index, "target"))
            if arm in {"context", "sham"}:
                views.append(torch.where(keep, image, shifted_images[patch_idx]))
                keys.append((index, "context"))
            if arm in {"plpd", "plpd_exp"}:
                views.append(torch.where(keep, weak_images[patch_idx], image))
                keys.append((index, "suppressed"))
        self.last_probe_views = len(views)
        outputs = self._forward_trace_view_batches(views, keys)
        stats = []
        for index, row in enumerate(candidates):
            region = torch.as_tensor(row["region"], device=images.device)
            supports = {kind: outputs[index, kind].softmax(0)[row["class_idx"]][region].mean().item()
                        for kind in ("target", "context", "suppressed") if (index, kind) in outputs}
            if arm in {"plpd", "plpd_exp"}:
                # Dense DeYO-inspired control: probability drop on the same mask.
                # Keep the confidence top-K and omit classification-only thresholds.
                drop = row["confidence"] - supports["suppressed"]
                if arm == "plpd_exp":
                    original = probabilities[row["batch_idx"]][:, region]
                    entropy = -(original * original.clamp_min(1e-8).log()).sum(0).mean().item()
                    reference = 0.4 * math.log(probabilities.shape[1])
                    weight = math.exp(reference - entropy) + math.exp(drop)
                else:
                    weight = max(0.0, drop)
            else:
                weight = min(supports.values())
            stats.append(dict(row, reliability=weight, supports=supports))
        return stats
