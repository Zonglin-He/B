"""Cross dense versus two-view regional entropy with the frozen CLS coefficient."""
from pathlib import Path
import sys

import torch

out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/"quality_only_supplement"))
import evaluate
from controls import ControlledTRACE


class FactorialTRACE(ControlledTRACE):
    @torch.no_grad()
    def estimate_trace_reliability(self, images, valid_mask=None, image_ids=None):
        if SPATIAL == "region":
            return super().estimate_trace_reliability(images,valid_mask=valid_mask,image_ids=image_ids)
        self.last_candidate_stats=[]
        self.last_probe_views=0
        return {"region_terms":[{"valid_mask":valid_mask}]}

    def trace_region_normalized_entropy(self, entropy, terms):
        if SPATIAL == "region":
            return super().trace_region_normalized_entropy(entropy,terms)
        valid=self.prepare_trace_valid_mask(terms[0]["valid_mask"],entropy.shape[-3],
                                            *entropy.shape[-2:],entropy.device)
        return entropy[...,valid].mean()


if __name__=="__main__":
    SPATIAL=sys.argv.pop(1)
    CLS=float(sys.argv.pop(1))
    assert SPATIAL in ("dense","region") and CLS in (0.,1.)
    evaluate.ControlledTRACE=FactorialTRACE
    original=evaluate.build_model
    def build(args,config,classes,roles):
        model,params=original(args,config,classes,roles)
        assert isinstance(model,FactorialTRACE)
        model.cls_entropy_weight=CLS
        return model,{**params,"cls_entropy_weight":CLS,"spatial_objective":SPATIAL}
    evaluate.build_model=build
    evaluate.OUT=out/"objective_study"
    evaluate.run(evaluate.parse_args())
