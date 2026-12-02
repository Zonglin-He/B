"""Verify vectorized indexing on the actual order and all trained parameters."""
import gc
import json
import sys
import time
from pathlib import Path

import torch

out=Path(__file__).resolve().parent
root=out.parents[1]
upstream=root/"outputs/mlmp_comparison/upstream"
sys.path[:0]=[str(upstream),str(out/"source")]
from adapt import METHOD_CLASSES
from baseline_fast.clipartt import CLIPARTT
from baseline_fast.watt import WATT
from clipartt_text import cache_frozen_prompts
from trace_ovss.configs import best_config
from trace_ovss.data import prepare_data
from utils.misc import set_global_seeds

torch.set_num_threads(2)
cfg=best_config("waterbirds_seg",root/"data")
cfg["batch_size"]=2
loader,v=prepare_data(cfg,workers=0)
x=next(iter(loader))["img_patches"].cuda()
def episode(name, fast):
    set_global_seeds(0)
    cls={"clipartt":CLIPARTT,"watt":WATT}[name] if fast else METHOD_CLASSES[name]
    opts=dict(steps=10) if name=="clipartt" else dict(watt_l=2,watt_m=5,prompt_dir=str(upstream/"prompts.yaml"))
    model=cls("naclip","ViT-L/14",0.001,v.classes,device="cuda",**opts)
    if name=="clipartt":
        cache_frozen_prompts(model)
    start=time.monotonic()
    losses=model.adapt(x)
    pred=model.evaluate(x).detach().cpu()
    layers=[p.detach().cpu().clone() for group in model.optimizer.param_groups for p in group["params"]]
    return losses,pred,layers,time.monotonic()-start
rows={}
for name in ["watt","clipartt"]:
    ref=episode(name,False)
    gc.collect()
    torch.cuda.empty_cache()
    fast=episode(name,True)
    same=(ref[0]==fast[0] and torch.equal(ref[1],fast[1]) and all(torch.equal(a,b) for a,b in zip(ref[2],fast[2],strict=True)))
    rows[name]=dict(losses_parameters_dense_logits_identical=same,native_seconds=ref[3],indexed_seconds=fast[3])
    (out/"gather_parity.json").write_text(json.dumps(rows,indent=2)+"\n")
    assert same, name
