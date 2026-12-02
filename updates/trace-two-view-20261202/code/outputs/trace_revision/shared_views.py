"""Budget diagnostic views by grouping separated candidates in the same image patch."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import binary_dilation
import torch
from torch.nn import functional as F

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/"quality_only_supplement"))
import evaluate
from controls import ControlledTRACE


def partitions(candidates):
    """Greedily group spatially separated, distinct-query candidates."""
    by_patch=defaultdict(list)
    for idx,row in enumerate(candidates):
        by_patch[row["batch_idx"]].append((idx,row))
    for patch, items in by_patch.items():
        groups=[]
        for idx,row in items:
            mask=row["region"]
            found=None
            for group in groups:
                if (len(group["indices"]) < 4 and row["class_idx"] not in group["classes"]
                        and group["area"]+row["area"] <= mask.size//4 and
                        not (group["margin"] & mask).any()):
                    found=group
                    break
            if found is None:
                groups.append(dict(indices=[idx], classes={row["class_idx"]}, union=mask.copy(),
                                   margin=binary_dilation(mask, iterations=2), area=row["area"]))
            else:
                found["indices"].append(idx)
                found["classes"].add(row["class_idx"])
                found["union"] |= mask
                found["margin"] |= binary_dilation(mask, iterations=2)
                found["area"] += row["area"]
        for group in groups:
            yield patch, group["union"], group["indices"]


class SharedViewsTRACE(ControlledTRACE):
    @torch.no_grad()
    def evaluate_trace_views(self, images, probabilities, candidates):
        if MODE=="exact":
            return super().evaluate_trace_views(images,probabilities,candidates)
        self.coverage(candidates)
        views, keys, owners, edited=[],[],{},{}
        for group,(patch, union, members) in enumerate(partitions(candidates)):
            image=images[patch:patch+1]
            mask=torch.as_tensor(union,device=images.device).float()[None,None]
            mask=F.interpolate(mask,size=images.shape[-2:],mode="nearest")
            if patch not in edited:
                edited[patch]=(self.make_trace_weak_image(image),self.make_trace_counterfactual_background(image))
            for view, context in enumerate(edited[patch]):
                views.append(image*mask + context*(1.0-mask))
                keys.append((group,view))
            for idx in members:
                owners[idx]=group
        self.last_probe_views=len(views)
        by_key=self._forward_trace_view_batches(views,keys)
        scores=[]
        for idx,row in enumerate(candidates):
            group=owners[idx]
            mask=torch.as_tensor(row["region"],device=images.device)
            support=[by_key[group,j].softmax(0)[row["class_idx"]][mask].mean().item() for j in (0,1)]
            scores.append(dict(row,reliability=min(support),target_support=support[0],
                               counterfactual_support=support[1]))
        return scores


if __name__=="__main__":
    MODE=sys.argv.pop(1)
    assert MODE in {"exact","shared"}
    holdout="--heldout-coco-object" in sys.argv
    if holdout:
        sys.argv.remove("--heldout-coco-object")
        episodes_for=evaluate.episodes_for
        def heldout_episodes(args,ds,cfg):
            assert args.dataset=="coco_object" and args.sample_episodes is None
            assert args.episode_seed is None and cfg["batch_size"]==14
            episodes=episodes_for(args,ds,cfg)
            pilot=set(np.random.default_rng(20261201).choice(len(episodes),size=36,replace=False))
            return [episode for index,episode in enumerate(episodes) if index not in pilot]
        evaluate.episodes_for=heldout_episodes
    evaluate.ControlledTRACE=SharedViewsTRACE
    original=evaluate.build_model
    def build(args,cfg,classes,roles):
        model,params=original(args,cfg,classes,roles)
        choices={**params,"diagnostic_assignment":MODE if args.arm=="quality" else "baseline"}
        if holdout:
            choices["excluded_pilot_episodes"]=36
        return model,choices
    evaluate.build_model=build
    evaluate.OUT=OUT/"efficient_study"
    evaluate.run(evaluate.parse_args())
