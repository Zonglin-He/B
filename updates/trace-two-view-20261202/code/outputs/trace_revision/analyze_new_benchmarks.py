"""Export fixed-protocol ADE20K comparisons and factorial objective contrasts."""
from pathlib import Path
import csv
import sys

import numpy as np

out = Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/"quality_only_supplement"))
from analyze import interval, load_cell
from summarize import mean_iou


def save(name, rows):
    if not rows:
        return
    p=out/name
    with p.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def transfer():
    rows=[]
    for label in ("ViT-L_14","ViT-B_16"):
        root=out/"transfer_study"/label
        p=root/"quality/result.json"
        if not p.exists():
            continue
        q=load_cell(p)
        for p in sorted(root.glob("*/result.json")):
            b=load_cell(p)
            if b[1]["arm"]=="quality":
                continue
            assert q[1]["images"]==b[1]["images"]==2000
            assert q[0]["vocabulary"]==b[0]["vocabulary"]
            assert q[0]["dataset_config"]==b[0]["dataset_config"]
            assert q[0]["method_config"]["lr"]==b[0]["method_config"]["lr"]==.001
            assert q[0]["method_config"]["steps"]==b[0]["method_config"]["steps"]==10
            lo,hi=interval(q,b)
            rows.append(dict(backbone=q[0]["backbone"],comparison=b[1]["arm"],images=2000,
                             quality=q[1]["mIoU"],baseline=b[1]["mIoU"],delta=q[1]["mIoU"]-b[1]["mIoU"],lo=lo,hi=hi))
    save("ade20k_transfer.csv",rows)
    print(len(rows),"verified ADE20K contrasts")


def factorial():
    rows=[]
    for dataset in ("coco_cd","coco_object"):
        paths=[out/"objective_study"/f"{dataset}_{mode}_cls{cls}"/"quality/result.json"
               for mode in ("dense","region") for cls in (0,1)]
        if not all(p.exists() for p in paths):
            continue
        cells=[load_cell(p) for p in paths]
        assert len({a[0]["order_sha256"] for a in cells})==1
        assert [a[0]["method_config"]["spatial_objective"] for a in cells]==["dense","dense","region","region"]
        assert [a[0]["method_config"]["cls_entropy_weight"] for a in cells]==[0,1,0,1]
        counts=[a[3] for a in cells]
        n=len(counts[0])
        weights = np.random.default_rng(2701).multinomial(n,np.full(n,1/n),4000).astype(float)
        point=np.array([a[1]["mIoU"] for a in cells])
        boot=np.array([mean_iou((weights @ c.reshape(n,-1)).reshape(4000,*c.shape[1:])) for c in counts])
        for name, vector in (
            ("region_minus_dense_cls0",(-1,0,1,0)), ("region_minus_dense_cls1",(0,-1,0,1)),
            ("cls_effect_dense",(-1,1,0,0)),("cls_effect_region",(0,0,-1,1)),
            ("interaction",(1,-1,-1,1)),
        ):
            lo,hi=np.quantile(np.asarray(vector)@boot,[.025,.975])
            rows.append(dict(dataset=dataset,contrast=name,images=cells[0][1]["images"],
                             dense_cls0=point[0],dense_cls1=point[1],region_cls0=point[2],region_cls1=point[3],
                             delta=np.asarray(vector)@point,lo=lo,hi=hi))
    save("objective_factorial.csv",rows)
    print(len(rows),"verified factorial contrasts")


if __name__=="__main__":
    transfer()
    factorial()
