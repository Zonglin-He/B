"""Check optimized and author CLIPArTT on one whole native episode."""
import gc
import json
import sys
from pathlib import Path

import torch

out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path[:0]=[str(root/"outputs/mlmp_comparison/upstream"),str(out/"source")]
from adapt.clipartt import CLIPARTT
from clipartt_text import cache_frozen_prompts
from trace_ovss.configs import best_config
from trace_ovss.data import prepare_data
from utils.misc import set_global_seeds

torch.set_num_threads(2)
cfg=best_config("coco_cd",root/"data")
cfg["batch_size"]=1
loader,v=prepare_data(cfg,workers=0)
x=next(iter(loader))["img_patches"].cuda()
def episode(cached):
    set_global_seeds(0)
    model=CLIPARTT("naclip","ViT-L/14",0.001,v.classes,steps=10,device="cuda")
    sizes=cache_frozen_prompts(model,verify_every_call=True) if cached else set()
    losses=model.adapt(x)
    out_logits=model.evaluate(x).detach().cpu()
    layers=[p.detach().cpu().clone() for group in model.optimizer.param_groups for p in group["params"]]
    return losses,out_logits,layers,sorted(sizes)
reference=episode(False)
gc.collect()
torch.cuda.empty_cache()
candidate=episode(True)
result=dict(images=1,steps=10,loss_trace_identical=reference[0]==candidate[0],
            dense_logits_identical=torch.equal(reference[1],candidate[1]),
            max_dense_logit_diff=(reference[1]-candidate[1]).abs().max().item(),
            layernorm_parameters_identical=all(torch.equal(a,b) for a,b in zip(reference[2],candidate[2],strict=True)),
            cached_text_sizes=candidate[3])
(out/"clipartt_parity.json").write_text(json.dumps(result,indent=2)+"\n")
print(result)
assert result["dense_logits_identical"] and result["layernorm_parameters_identical"] and result["loss_trace_identical"]
