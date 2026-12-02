"""Verify location controls and export matched episode and score contrasts."""
from pathlib import Path
import csv
import sys

import numpy as np
from scipy.stats import spearmanr

out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/"quality_only_supplement"))
from analyze import interval, load_cell

rows=[]
for dataset in ("coco_cd","coco_object"):
    cells={}
    for mode in ("native","near","far"):
        path=out/"context_study"/f"{dataset}_{mode}"/"quality/result.json"
        if not path.exists():
            continue
        cell=load_cell(path)
        assert cell[0]["method_config"]["context_edit"]==mode
        cells[mode]=cell
    for first, second in (("near","far"),("native","near"),("native","far")):
        if not(first in cells and second in cells):
            continue
        a,b=cells[first],cells[second]
        for ep_a,ep_b in zip(a[2],b[2],strict=True):
            assert ep_a["candidate_sha256"]==ep_b["candidate_sha256"]
            assert ep_a["diagnostics"]==ep_b["diagnostics"]
        weights_a,weights_b=(np.concatenate([ep["weights"] for ep in c[2]]) for c in (a,b))
        lo,hi=interval(a,b)
        rows.append(dict(dataset=dataset,n_images=a[1]["images"],a=first,b=second,
                         mIoU_a=a[1]["mIoU"],mIoU_b=b[1]["mIoU"],delta=a[1]["mIoU"]-b[1]["mIoU"],
                         ci95_lower=lo,ci95_upper=hi,
                         score_mean_a=float(weights_a.mean()),score_mean_b=float(weights_b.mean()),
                         score_rank_correlation=float(spearmanr(weights_a,weights_b).statistic)))
if rows:
    with (out/"context_location_study.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
print(len(rows),"verified contrasts")
