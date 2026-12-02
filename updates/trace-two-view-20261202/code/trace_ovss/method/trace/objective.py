"""Region-normalized entropy objective for TRACE."""

from __future__ import annotations

import torch

from .constants import EPS


class TraceObjectiveMixin:
    """Apply detached candidate reliability to one spatial entropy loss."""

    @staticmethod
    def trace_region_normalized_entropy(entropy_per_pixel, region_terms):
        numerator = entropy_per_pixel.sum() * 0.0
        denominator = entropy_per_pixel.new_tensor(0.0)

        for term in region_terms:
            reliability = float(term["rho"])
            if reliability <= EPS:
                continue
            mask = term["mask"].to(
                device=entropy_per_pixel.device,
                dtype=torch.bool,
            )
            if not mask.any():
                continue
            batch_idx = int(term["batch_idx"])
            if entropy_per_pixel.ndim == 4:
                region_entropy = entropy_per_pixel[:, batch_idx][:, mask].mean()
            else:
                region_entropy = entropy_per_pixel[batch_idx][mask].mean()
            rho = entropy_per_pixel.new_tensor(reliability)
            numerator = numerator + rho * region_entropy
            denominator = denominator + rho

        if float(denominator.detach().item()) <= EPS:
            return numerator
        return numerator / denominator

    @staticmethod
    def trace_softmax_entropy(logits, dim=-3):
        return -(logits.softmax(dim) * logits.log_softmax(dim)).sum(dim)
