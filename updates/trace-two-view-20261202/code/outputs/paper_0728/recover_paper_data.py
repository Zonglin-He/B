"""Reconstruct published-era Context lists and audit both COCO Object masks."""
from __future__ import annotations
from collections import Counter
import hashlib
import importlib.util
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

out=Path(__file__).resolve().parent
root=out.parents[1]
data=root/"data"
sys.path.insert(0,str(data/".downloads/pydeps"))
spec=importlib.util.spec_from_file_location("historical_converter",out/"history/experiments/prepare_mlmp_data.py")
legacy=importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)

context=data/"VOCdevkit/VOC2012"
historical=out/"context_fallback"
historical.mkdir(exist_ok=True)
for dirname in ("JPEGImages","SegmentationClassContext"):
    link=historical/dirname
    if not link.is_symlink():
        link.symlink_to(context/dirname,target_is_directory=True)
ids=sorted(p.stem for p in (context/"SegmentationClassContext").glob("*.png") if (context/"JPEGImages"/(p.stem+".jpg")).is_file())
assert len(ids)==10103
train,val=legacy.split_pascal_context_ids(ids,None)
assert len(train)==4998 and len(val)==5105 and val==ids[-5105:]
split=historical/"ImageSets/SegmentationContext"
split.mkdir(parents=True,exist_ok=True)
for name,rows in (("val",val),("train",train)):
    (split/(name+".txt")).write_text("\n".join(rows)+"\n")
official=(context/"ImageSets/SegmentationContext/val.txt").read_text().split()
assert len(official)==len(set(official))==5105
with tarfile.open(data/".downloads/context-trainval.tar.gz") as archive:
    raw={int(idx):name.strip() for idx,name in (line.split(":",1) for line in archive.extractfile("labels.txt").read().decode().splitlines() if ":" in line)}
target={legacy.normalize_context_name(name):i for i,name in enumerate(legacy.PASCAL_CONTEXT_60)}
actual=(out/"source/trace_ovss/resources/class_names/cls_context59.txt").read_text().split()
assert all(target.get(legacy.normalize_context_name(v),0)==(actual.index(v)+1 if v in actual else 0) for v in raw.values())
case="2009_001759"
earlier="2009_001828"
context_checks=dict(overlap=len(set(val).intersection(official)),count=len(val),source_labels_checked=len(raw),
    final_diagnostic_case=case,diagnostic_limit=512,official_index=official.index(case),reconstructed_index=val.index(case),
    earlier_qualitative_case=earlier,earlier_in_official=earlier in official,earlier_in_reconstruction=earlier in val,
    historical_val_sha256=hashlib.sha256((split/"val.txt").read_bytes()).hexdigest())
(out/"context_split_verification.json").write_text(json.dumps(context_checks,indent=2)+"\n")

maps=data/"coco_mlmp/annotations/val2017"
paths=sorted(maps.glob("*_instanceTrainIds.png"))
assert len(paths)==5000
identical=0
total_pixels=0
different=0
ignore_old=0
digest=hashlib.sha256()
for path in paths:
    new=np.asarray(Image.open(path))
    old=np.asarray(Image.open(data/"coco_stuff/annotations/val2017"/path.name))
    assert new.shape==old.shape and new.max()<=80
    total_pixels+=new.size
    ignore_old+=int((old==255).sum())
    delta=int(np.count_nonzero(new!=old))
    identical+=int(delta==0)
    different+=delta
    digest.update(path.name.encode()+b"\0"+hashlib.sha256(path.read_bytes()).digest())
record=dict(images=len(paths),identical_images=identical,changed_images=len(paths)-identical,
    changed_pixels=different,total_pixels=total_pixels,changed_percent=100*different/total_pixels,
    stuff_derived_ignore_pixels=ignore_old,coco_instance_masks_sha256=digest.hexdigest(),
    annotations_sha256=hashlib.sha256((data/".downloads/coco_instances/annotations/instances_val2017.json").read_bytes()).hexdigest())
(out/"coco_object_data_verification.json").write_text(json.dumps(record,indent=2)+"\n")
print(context_checks,record)
