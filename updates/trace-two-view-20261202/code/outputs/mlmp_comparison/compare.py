"""Use TRACE's VOC20 data and metric code for reproducible paired evaluations."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from trace_ovss.cli import collapse_class_extensions, set_global_seed
from trace_ovss.configs import VISION_OUTPUTS, best_config
from trace_ovss.data import prepare_data
from trace_ovss.data.roles import class_roles_for, extend_class_roles
from trace_ovss.evaluation import SegmentationMetrics
from trace_ovss.method.trace import TRACE

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["train-pilot", "mlmp"])
p.add_argument("--upstream", type=Path)
args = p.parse_args()
out = Path(__file__).resolve().parent
torch.set_num_threads(2)
set_global_seed(0)
cfg = best_config("voc20", "data")
loader, voc = prepare_data(cfg, workers=0)
ds = loader.dataset
if args.mode == "train-pilot":
    root = ds.data_dir
    candidates = (root/"ImageSets/Segmentation/train.txt").read_text().splitlines()
    ids = sorted(np.random.default_rng(20261130).choice(sorted(candidates),96,replace=False))
    assert not set(ids).intersection(path.stem for path, _ in ds.samples)
    ds.samples = [(root/"JPEGImages"/(i+".jpg"),root/"SegmentationClass"/(i+".png")) for i in ids]
    roles = extend_class_roles(class_roles_for(cfg["dataset"],voc.classes),voc.extension_to_class)
    model = TRACE(classes=voc.extensions, class_roles=roles, device="cuda", **{
        k:cfg[k] for k in ("lr","steps","trace_max_regions","trace_view_batch_size")})
    methods = ["released","cls1"]
else:
    sys.path.insert(0,str(args.upstream.resolve()))
    from adapt.mlmp import MLMP
    model = MLMP("naclip","ViT-L/14",0.001,voc.extensions,vision_outputs=VISION_OUTPUTS,
                 alpha_cls=1.,steps=10,prompt_dir=str(args.upstream/"prompts.yaml"),device="cuda")
    methods = ["mlmp"]
meters = {k:SegmentationMetrics(len(voc.classes)) for k in methods}
rows = []
for idx in range(len(ds)):
    sample = ds[idx]
    x = sample["img_patches"].cuda()
    row = {"id":ds.samples[idx][0].stem}
    for name in methods:
        if args.mode == "train-pilot":
            model.cls_entropy_weight = float(name == "cls1")
        losses = model.adapt(x)
        assert len(losses) == model.steps and np.isfinite(losses).all()
        logits = model.evaluate(x)[0]
        pred = collapse_class_extensions(logits.softmax(0),voc.extension_to_class).argmax(0)
        batch = SegmentationMetrics(len(voc.classes))
        batch.update(pred,sample["gt"][0])
        meters[name].update(pred,sample["gt"][0])
        row[name] = {s:getattr(batch,s).tolist() for s in ("intersection","union")}
    rows.append(row)
    if (idx+1)%100 == 0:
        print(idx+1,flush=True)
summary = {"images":len(rows),"batch_size":1,"results":{k:m.compute() for k,m in meters.items()},
           "ids_sha256":hashlib.sha256("\n".join(r["id"] for r in rows).encode()).hexdigest()}
(out/(args.mode+".json")).write_text(json.dumps(summary,indent=2)+"\n")
(out/(args.mode+"-rows.jsonl")).write_text("".join(json.dumps(row)+"\n" for row in rows))
print(summary)
