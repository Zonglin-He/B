"""Recompute two illustrative matched candidates and render their actual probe images."""
from __future__ import annotations

from argparse import Namespace
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, binary_erosion
import torch
from torch.nn import functional as F

out = Path(__file__).resolve().parent
supp = out.parent / "quality_only_supplement"
sys.path.insert(0,str(supp))
import evaluate
from trace_ovss.cli import build_patch_image_ids, build_patch_valid_mask, set_global_seed
from trace_ovss.data.datasets import trace_collate

SOURCE = supp/"audit_cd/quality/episodes.jsonl"
FONT = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
CELL = 224
GAP = 10


def choose(rows):
    candidates = [dict(r, episode=i) for i,row in enumerate(rows) for r in row["candidates"]
                  if r["cls"] > 0 and r["initial_correct"] >= 12 and r["initial_correct"]/r["n_valid"] >= .9]
    low = [r for r in candidates if r["correct_to_wrong"] >= 2]
    high = [r for r in candidates if r["correct_to_wrong"] == 0]
    options = [(a,b) for a in low for b in high
               if a["cls"]==b["cls"] and a["image"]!=b["image"]
               and abs(a["kappa"]-b["kappa"])<=.05
               and abs(math.log2(a["area"])-math.log2(b["area"]))<=1
               and a["weight"]<b["weight"]]
    return sorted(max(options, key=lambda p:p[1]["weight"]-p[0]["weight"]),key=lambda r:r["weight"])


def rgb(value, model):
    return np.rint((value*model._std+model._mean)[0].permute(1,2,0).cpu().numpy()).clip(0,255).astype("uint8")


def overlay(array, mask):
    result = array.copy()
    edge = binary_dilation(mask,iterations=2) & ~binary_erosion(mask,iterations=1)
    result[edge] = (255,183,44)
    return Image.fromarray(result)


def model_cases(rows, cases):
    args = Namespace(dataset="coco_cd",split="official",cohort=None,batch_size=28,
                     backbone="ViT-L/14",arm="quality",lr=None,steps=None,max_regions=None)
    cfg, dataset, names, classes, roles, mapping, _ = evaluate.setup_data(args)
    index = {str(p[0]):i for i,p in enumerate(dataset.samples)}
    torch.set_num_threads(2)
    set_global_seed(0)
    model, _ = evaluate.build_model(args,cfg,classes,roles)
    panels, provenance = [], []
    for case in cases:
        ids = rows[case["episode"]]["images"]
        batch = trace_collate([dataset[index[ident]] for ident in ids])
        patch_idx = ids.index(case["image"])
        images = batch["img_patches"].cuda()
        mask = build_patch_valid_mask(batch["meta"],cfg["patch_size"],cfg["patch_stride"],images.device)
        indices = build_patch_image_ids(batch["meta"],images.device)
        with torch.no_grad():
            model.estimate_trace_reliability(images, valid_mask=mask,image_ids=indices)
            item, = [r for r in model.last_candidate_stats if r["batch_idx"]==patch_idx
                     and r["class_idx"]==case["cls"] and r["area"]==case["area"]
                     and abs(r["confidence"]-case["kappa"])<1e-5
                     and abs(r["reliability"]-case["weight"])<1e-5]
            image = images[patch_idx:patch_idx+1]
            candidate = torch.as_tensor(item["region"],device="cuda")[None,None].float()
            preserve = F.interpolate(candidate,size=image.shape[-2:],mode="nearest")
            mask_vis = preserve[0,0].bool().cpu().numpy()
            w = preserve*image+(1-preserve)*model.make_trace_weak_image(image)
            p = preserve*image+(1-preserve)*model.make_trace_counterfactual_background(image)
            panels.append([overlay(rgb(value,model),mask_vis) for value in (image,w,p)])
            provenance.append(dict(case, name=names[case["cls"]], weak=item["target_support"],
                                   pert=item["counterfactual_support"]))
    return panels, provenance


def render(panels, provenance):
    width = 3*CELL+4*GAP
    height = 2*CELL+112
    canvas = Image.new("RGB",(width,height),"white")
    draw = ImageDraw.Draw(canvas)
    body = ImageFont.truetype(FONT,16)
    bold = ImageFont.truetype(BOLD,18)
    for i, label in enumerate(("Original image","Weakened surroundings","Perturbed surroundings")):
        center = GAP+i*(CELL+GAP)+CELL//2
        draw.text((center,17),label,fill="#183452",font=bold,anchor="mm")
    for r,(images,data) in enumerate(zip(panels,provenance,strict=True)):
        y = 31+r*(CELL+40)
        for c,im in enumerate(images):
            canvas.paste(im,(GAP+c*(CELL+GAP),y))
        n=data["initial_correct"]
        lost=data["correct_to_wrong"]
        values = (
            f"{data['name'].capitalize()}  |  initial confidence {data['kappa']:.2f}  |  "
            f"supports {data['weak']:.2f}, {data['pert']:.2f}  |  "
            f"quality {data['weight']:.2f}  |  lost {lost}/{n} correct tokens"
        )
        draw.text((width//2,y+CELL+17),values,fill="#122b44",font=body,anchor="mm")
    stem=out/"figures/context_cases"
    canvas.save(stem.with_suffix(".png"))
    canvas.save(stem.with_suffix(".pdf"),resolution=120)
    stem.with_suffix(".json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__ == "__main__":
    rows = list(map(json.loads,SOURCE.read_text().splitlines()))
    render(*model_cases(rows,choose(rows)))
