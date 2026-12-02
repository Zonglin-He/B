"""Paired test of image-balanced versus pooled region weighting."""
from pathlib import Path
import sys
import torch

out = Path(__file__).resolve().parent
supplement = out.parent / "quality_only_supplement"
sys.path.insert(0, str(supplement))
import evaluate
from controls import ControlledTRACE
from trace_ovss.method.trace.constants import EPS


class ImageBalancedTRACE(ControlledTRACE):
    """Normalize region weights within each image, then average valid images."""

    def adapt(self, images, valid_mask=None, image_ids=None):
        self.patch_to_image = (
            image_ids.detach().cpu().tolist() if image_ids is not None else list(range(len(images)))
        )
        return super().adapt(images, valid_mask=valid_mask, image_ids=image_ids)

    def trace_region_normalized_entropy(self, entropy, terms):
        numerators = {}
        denominators = {}
        for term in terms:
            weight = float(term["rho"])
            if weight <= EPS:
                continue
            patch = term["batch_idx"]
            location = term["mask"].to(device=entropy.device, dtype=torch.bool)
            values = entropy[:, patch] if entropy.ndim == 4 else entropy[patch]
            region_entropy = values[..., location].mean()
            image = self.patch_to_image[patch]
            if image in numerators:
                numerators[image] = numerators[image] + weight * region_entropy
                denominators[image] += weight
            else:
                numerators[image] = weight * region_entropy
                denominators[image] = weight
        if not numerators:
            return entropy.sum() * 0.0
        return torch.stack([numerators[i] / denominators[i] for i in numerators]).mean()


mode = sys.argv.pop(1)
assert mode in {"pooled", "per_image"}
if mode == "per_image":
    evaluate.ControlledTRACE = ImageBalancedTRACE

build_model = evaluate.build_model
def make_model(args, config, classes, roles):
    model, choices = build_model(args, config, classes, roles)
    assert args.arm == "quality"
    return model, {**choices, "weight_normalization": mode}

evaluate.build_model = make_model
evaluate.OUT = out / "batch_study"
evaluate.run(evaluate.parse_args())
