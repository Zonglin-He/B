"""Compare near and far edits of equal area and equal RGB edit energy."""

from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from context_location import ControlledTRACE, edit_mask, evaluate

OUT = Path(__file__).resolve().parent


def matched_pair(image, proposal, near, far):
    delta = proposal - image
    differences = torch.stack([delta * edit for edit in (near, far)])
    norms = differences.square().mean(dim=(1, 2, 3, 4)).sqrt()
    common = norms.min()
    scales = torch.where(norms > 0, common / norms.clamp_min(torch.finfo(norms.dtype).tiny), 0)
    edits = image + differences * scales[:, None, None, None, None]
    realized = (edits - image).square().mean(dim=(1, 2, 3, 4)).sqrt()
    return edits, torch.stack((common, realized[0], realized[1]))


class EnergyMatchedTRACE(ControlledTRACE):
    @torch.no_grad()
    def evaluate_trace_views(self, images, probabilities, candidates):
        self.coverage(candidates)
        views, keys, transformations, energies = [], [], {}, []
        for index, row in enumerate(candidates):
            patch = row["batch_idx"]
            image = images[patch:patch + 1]
            if patch not in transformations:
                transformations[patch] = (self.make_trace_weak_image(image),
                                          self.make_trace_counterfactual_background(image))
            region = row["region"]
            low_near, low_far = [edit_mask(region, mode) for mode in ("near", "far")]
            assert low_near.sum() == low_far.sum() and not ((low_near | low_far) & region).any()
            near, far = [F.interpolate(torch.as_tensor(mask, device=images.device)[None, None].float(),
                                       size=image.shape[-2:], mode="nearest").bool()
                         for mask in (low_near, low_far)]
            for j, proposal in enumerate(transformations[patch]):
                # Undo the shared CLIP normalization before measuring RGB change.
                rgb_image = image * self._std + self._mean
                rgb_proposal = proposal * self._std + self._mean
                pair, summary = matched_pair(rgb_image, rgb_proposal, near, far)
                mask = (near, far)[self.edit_index]
                normalized = (pair[self.edit_index] - self._mean) / self._std
                views.append(torch.where(mask, normalized, image))
                keys.append((index, j))
                energies.append(summary)
        measured = torch.stack(energies).cpu()
        torch.testing.assert_close(measured[:, 1], measured[:, 2], atol=2e-5, rtol=2e-5)
        self.audit_views += len(energies)
        self.audit_max_rms_gap = max(self.audit_max_rms_gap, (measured[:, 1] - measured[:, 2]).abs().max().item())
        self.audit_mean_rms_sum += measured[:, 0].sum().item()
        self.last_probe_views = len(keys)
        logits = self._forward_trace_view_batches(views, keys)
        result = []
        for index, row in enumerate(candidates):
            mask = torch.as_tensor(row["region"], device=images.device)
            scores = [logits[index, j].softmax(0)[row["class_idx"]][mask].mean().item() for j in range(2)]
            result.append(dict(row, reliability=min(scores), target_support=scores[0],
                               counterfactual_support=scores[1]))
        return result


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    assert mode in {"near", "far"}
    args = evaluate.parse_args()
    assert args.transitions and args.arm == "quality" and args.dataset in {"coco_cd", "coco_object"}
    args_for_object = args.dataset == "coco_object"
    assert args.sample_episodes == (36 if args_for_object else None)
    raw_build = evaluate.build_model
    holder = {}

    def build(args, config, classes, roles):
        model, parameters = raw_build(args, config, classes, roles)
        model.edit_index = ("near", "far").index(mode)
        model.audit_views = 0
        model.audit_max_rms_gap = 0.0
        model.audit_mean_rms_sum = 0.0
        holder["model"] = model
        return model, dict(parameters, context_edit=mode, matching="complement_area_rgb_rms",
                           fraction_of_outside_tokens_edited=.5, magnitude="candidate-wise minimum")

    evaluate.OUT = OUT / "context_energy_study"
    evaluate.ControlledTRACE = EnergyMatchedTRACE
    evaluate.build_model = build
    evaluate.run(args)
    model = holder["model"]
    if model.audit_views:
        evaluate.atomic_json(evaluate.OUT / args.name / args.arm / "intensity_audit.json", dict(
            views=model.audit_views, max_rms_gap=model.audit_max_rms_gap,
            mean_common_rms=model.audit_mean_rms_sum / model.audit_views))
