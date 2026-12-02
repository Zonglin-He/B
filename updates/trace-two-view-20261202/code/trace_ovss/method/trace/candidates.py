"""Deterministic candidate construction from dense OVSS predictions."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from scipy import ndimage


class TraceCandidateMixin:
    """Extract top-K connected components across patches of each image."""

    def collect_trace_candidates(
        self,
        probabilities,
        predictions,
        valid_mask=None,
        image_ids=None,
    ):
        batch, _, height, width = probabilities.shape
        if valid_mask is None:
            valid_mask = torch.ones(
                (batch, height, width),
                device=probabilities.device,
                dtype=torch.bool,
            )

        if image_ids is None:
            image_ids = torch.arange(batch, device=probabilities.device)
        image_ids = torch.as_tensor(
            image_ids,
            device=probabilities.device,
            dtype=torch.long,
        )
        if image_ids.numel() != batch:
            raise ValueError(
                f"image_ids has {image_ids.numel()} entries for {batch} patches"
            )

        candidates_by_image = defaultdict(list)
        for batch_idx in range(batch):
            image_idx = int(image_ids[batch_idx].item())
            pred_np = predictions[batch_idx].detach().cpu().numpy()
            valid_np = valid_mask[batch_idx].detach().cpu().numpy().astype(bool)

            for class_idx in sorted(int(idx) for idx in np.unique(pred_np[valid_np])):
                class_mask = np.logical_and(pred_np == class_idx, valid_np)
                components, count = ndimage.label(class_mask)
                for component_idx in range(1, count + 1):
                    region = components == component_idx
                    area = int(region.sum())
                    if area == 0:
                        continue
                    region_mask = torch.from_numpy(region).to(
                        device=probabilities.device,
                        dtype=torch.bool,
                    )
                    confidence = float(
                        probabilities[batch_idx, class_idx][region_mask].mean().item()
                    )
                    candidates_by_image[image_idx].append(
                        {
                            "batch_idx": batch_idx,
                            "image_idx": image_idx,
                            "class_idx": class_idx,
                            "class_name": self.classes[class_idx],
                            "role": self.class_roles[class_idx],
                            "region": region,
                            "area": area,
                            "confidence": confidence,
                            "component_idx": component_idx,
                        }
                    )

        selected = []
        all_candidates = []
        for image_idx in sorted(candidates_by_image):
            candidates = candidates_by_image[image_idx]
            candidates.sort(
                key=lambda item: (
                    -item["confidence"],
                    -item["area"],
                    item["class_idx"],
                    item["component_idx"],
                )
            )
            selected.extend(candidates[: self.trace_max_regions])
            all_candidates.extend(candidates)

        self.last_candidate_proposals = (
            all_candidates if self.record_candidate_proposals else []
        )
        return selected
