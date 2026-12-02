"""Compare equal-area near and far context edits while preserving every candidate pixel."""
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch.nn import functional as F

out = Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/"quality_only_supplement"))
import evaluate
from controls import ControlledTRACE


def edit_mask(candidate, arm):
    outside = np.flatnonzero(~candidate)
    area = len(outside)//2
    mask = np.zeros(candidate.size,dtype=bool)
    if area:
        distance = distance_transform_edt(~candidate).ravel()[outside]
        ranked = outside[np.argsort(distance, kind="stable")]
        indices = ranked[:area] if arm=="near" else ranked[-area:]
        mask[indices] = True
    return mask.reshape(candidate.shape)


class ContextLocationTRACE(ControlledTRACE):
    @torch.no_grad()
    def evaluate_trace_views(self, images, probabilities, candidates):
        if MODE == "native":
            return super().evaluate_trace_views(images,probabilities,candidates)
        self.coverage(candidates)
        views, keys, transformations = [], [], {}
        for idx, candidate in enumerate(candidates):
            patch = candidate["batch_idx"]
            image = images[patch:patch+1]
            candidate_mask = candidate["region"]
            chosen = edit_mask(candidate_mask,MODE)
            mask = torch.as_tensor(chosen,device=image.device)[None,None]
            mask = F.interpolate(mask.float(),size=image.shape[-2:],mode="nearest").bool()
            if patch not in transformations:
                transformations[patch] = (self.make_trace_weak_image(image),
                                          self.make_trace_counterfactual_background(image))
            for view, altered in enumerate(transformations[patch]):
                views.append(torch.where(mask,altered,image))
                keys.append((idx,view))
        self.last_probe_views=len(views)
        logits = self._forward_trace_view_batches(views,keys)
        rows=[]
        for idx,candidate in enumerate(candidates):
            mask=torch.as_tensor(candidate["region"],device=images.device)
            readout=[logits[idx,j].softmax(0)[candidate["class_idx"]][mask].mean().item() for j in range(2)]
            rows.append(dict(candidate,reliability=min(readout),target_support=readout[0],counterfactual_support=readout[1]))
        return rows


if __name__ == "__main__":
    MODE = sys.argv.pop(1)
    assert MODE in {"near","far","native"}
    evaluate.ControlledTRACE = ContextLocationTRACE
    original = evaluate.build_model
    def build(args, config, classes, roles):
        model, params = original(args,config,classes,roles)
        return model, {**params,"context_edit":MODE,
                       "fraction_of_outside_tokens_edited":1.0 if MODE=="native" else 0.5}
    evaluate.build_model=build
    evaluate.OUT=out/"context_study"
    evaluate.run(evaluate.parse_args())
