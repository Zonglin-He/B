"""Exercise complete adaptation and scoring for one COCO-CD batch per method."""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

out = Path(__file__).resolve().parent
root = out.parents[1]
upstream = root/"outputs/mlmp_comparison/upstream"
sys.path[:0] = [str(upstream), str(out/"source")]
from adapt import METHOD_CLASSES
from trace_ovss.configs import VISION_OUTPUTS, best_config
from trace_ovss.data import prepare_data
from trace_ovss.evaluation import SegmentationMetrics
from utils.misc import set_global_seeds

torch.set_num_threads(2)
cfg = best_config("coco_cd",root/"data")
cfg["batch_size"] = 4
loader, vocab = prepare_data(cfg,workers=0)
data = next(iter(loader))
images = data["img_patches"].cuda()
rows = []
for name in sys.argv[1:]:
    set_global_seeds(0)
    opts = dict(ovss_type="naclip", ovss_backbone="ViT-L/14",classes=vocab.classes,lr=.001,device="cuda")
    if name!="watt":
        opts["steps"]=10
    if name in {"mlmp","watt"}:
        opts["prompt_dir"]=str(upstream/"prompts.yaml")
    if name=="mlmp":
        opts.update(vision_outputs=VISION_OUTPUTS,alpha_cls=1.)
    if name=="watt":
        opts.update(watt_l=2,watt_m=5)
    model=METHOD_CLASSES[name](**opts)
    if name == "clipartt":
        from clipartt_text import cache_frozen_prompts
        checked = cache_frozen_prompts(model, verify_every_call=True)
    torch.cuda.reset_peak_memory_stats()
    started=time.monotonic()
    losses=model.adapt(images)
    if not np.isfinite(losses).all():
        raise ValueError(f"{name} produced nonfinite losses")
    logits=model.evaluate(images)
    metrics=SegmentationMetrics(len(vocab.classes))
    assert len(data["gt"])==len(logits)==4
    for pred,gt in zip(logits,data["gt"]):
        metrics.update(pred.softmax(0).argmax(0),gt[0])
    rows.append(dict(method=name,images=4,losses=len(losses),scores=metrics.compute(),seconds=time.monotonic()-started,peak_mib=torch.cuda.max_memory_allocated()//2**20))
    (out/("clipartt_smoke.json" if sys.argv[1:]==["clipartt"] else "method_smoke.json")).write_text(json.dumps(rows,indent=2)+"\n")
    print(rows[-1],flush=True)
    del model,logits
    gc.collect()
    torch.cuda.empty_cache()
