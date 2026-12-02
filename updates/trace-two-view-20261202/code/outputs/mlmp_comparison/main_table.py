"""Paired VOC20 evaluation under the MLMP main-table protocol; run from TRACE."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch
from trace_ovss.cli import collapse_class_extensions, set_global_seed
from trace_ovss.configs import VISION_OUTPUTS, best_config
from trace_ovss.data import prepare_data
from trace_ovss.data.datasets import CLIP_MEAN, CLIP_STD
from trace_ovss.data.roles import class_roles_for, extend_class_roles
from trace_ovss.evaluation import SegmentationMetrics
from trace_ovss.method.trace import TRACE

OUT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("method",choices=["pilot", "mlmp", "trace", "trace_cls"])
args = parser.parse_args()
set_global_seed(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.set_num_threads(2)
cv2.setNumThreads(1)
cfg = best_config("voc20", "data")
loader, vocab = prepare_data(cfg, workers=0)
ds = loader.dataset
root = ds.data_dir
split = "train" if args.method == "pilot" else "val"
ids = (root/f"ImageSets/Segmentation/{split}.txt").read_text().split()
if split == "train":
    ids = sorted(np.random.default_rng(20261130).choice(sorted(ids),96,replace=False))
    assert not set(ids).intersection(p.stem for p,_ in ds.samples)
else:
    assert len(ids) == len(set(ids)) == len(ds) == 1449
cache = []
for stem in ids:
    bgr = cv2.imread(str(root/"JPEGImages"/(stem+".jpg")),cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(cv2.resize(bgr,(224,224),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
    with Image.open(root/"SegmentationClass"/(stem+".png")) as mask:
        labels = cv2.resize(np.array(mask),(224,224),interpolation=cv2.INTER_NEAREST)
    cache.append((torch.from_numpy(rgb).permute(2,0,1),torch.from_numpy(ds._prepare_labels(labels).astype(np.uint8))))
if args.method == "mlmp":
    up = OUT/"upstream"
    sys.path.insert(0,str(up))
    from adapt.mlmp import MLMP
    model = MLMP("naclip","ViT-L/14",0.001,vocab.extensions,vision_outputs=VISION_OUTPUTS,
                 alpha_cls=1.,steps=10,prompt_dir=str(up/"prompts.yaml"),device="cuda")
    names = ["mlmp", "frozen_mlmp"]
else:
    roles = extend_class_roles(class_roles_for(cfg["dataset"],vocab.classes),vocab.extension_to_class)
    model = TRACE(classes=vocab.extensions, class_roles=roles, device="cuda",
                  lr=0.001, steps=10, trace_max_regions=8,trace_view_batch_size=24)
    names = ["trace","trace_cls"] if args.method in ("pilot", "trace") else [args.method]
trials = []
# Use the same seed-specific permutation for every algorithm.
for seed in range(1 if args.method=="pilot" else 3):
    order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed)).tolist()
    path = OUT/f"{args.method}_trial{seed}.json"
    assert not path.exists(),f"Trial output already exists: {path}"
    meters = {key:SegmentationMetrics(len(vocab.classes)) for key in names}
    count = 0
    with path.with_suffix(".jsonl").open("w") as stream:
        for start in range(0,len(ids),2):
            batch = order[start:start+2]
            inputs = ((torch.stack([cache[i][0] for i in batch]).float()-CLIP_MEAN)/CLIP_STD).cuda()
            row = {"ids":[ids[i] for i in batch]}
            for key in names:
                if key == "frozen_mlmp":
                    model.reset()
                else:
                    if args.method != "mlmp":
                        model.cls_entropy_weight = float(key=="trace_cls")
                    losses = model.adapt(inputs)
                    if len(losses)!=10 or not np.isfinite(losses).all():
                        raise ValueError(f"Invalid trajectory {losses}")
                logits = model.evaluate(inputs)
                stats = SegmentationMetrics(len(vocab.classes))
                for j,i in enumerate(batch):
                    pred = collapse_class_extensions(logits[j].softmax(0),vocab.extension_to_class).argmax(0)
                    stats.update(pred,cache[i][1])
                for k in ("intersection","union","predicted","target"):
                    getattr(meters[key],k).add_(getattr(stats,k))
                row[key] = {k:getattr(stats,k).tolist() for k in ("intersection","union")}
            stream.write(json.dumps(row)+"\n")
            count += len(batch)
            if count%200==0:
                stream.flush()
                print(args.method, seed, count, flush=True)
    report = dict(seed=seed, split=split, images=count, batch_size=2, steps=10, lr=0.001,
                  class_extensions=True, order_sha256=hashlib.sha256("\n".join(ids[i] for i in order).encode()).hexdigest(),
                  scores={k:m.compute() for k,m in meters.items()})
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)
    trials.append(report)
summary = {key:{"mean":float(np.mean([r["scores"][key]["mIoU"] for r in trials])),
                "std":float(np.std([r["scores"][key]["mIoU"] for r in trials]))} for key in names}
(OUT/(args.method+"_summary.json")).write_text(json.dumps(summary,indent=2)+"\n")
