"""Verify grouped versus separate views and compare directly with the timed MLMP arm."""
from pathlib import Path
import csv
import sys

import numpy as np
from scipy.stats import spearmanr

out=Path(__file__).resolve().parent
paper=out.parent/"quality_only_supplement"
sys.path.insert(0,str(paper))
from analyze import interval, load_cell

timed_mlmp=load_cell(paper/"budget_obj/mlmp/result.json")
rows=[]
for suite in ("object_k8","object_k16","cd","object_holdout"):
    a,b=(out/"efficient_study"/f"{suite}_{mode}"/"quality/result.json" for mode in ("exact","shared"))
    if not(a.exists() and b.exists()):
        continue
    exact, shared=(load_cell(x) for x in (a,b))
    assert exact[0]["method_config"]["diagnostic_assignment"]=="exact"
    assert shared[0]["method_config"]["diagnostic_assignment"]=="shared"
    assert {k:v for k,v in exact[0]["method_config"].items() if k!="diagnostic_assignment"}=={
        k:v for k,v in shared[0]["method_config"].items() if k!="diagnostic_assignment"}
    lower,upper=interval(shared,exact)
    weights_a,weights_b=(np.concatenate([ep["weights"] for ep in c[2]]) for c in (exact,shared))
    assert all(e["diagnostics"] >= s["diagnostics"] for e,s in zip(exact[2],shared[2],strict=True))
    result=dict(suite=suite,images=shared[1]["images"],exact_mIoU=exact[1]["mIoU"],
                shared_mIoU=shared[1]["mIoU"],delta=shared[1]["mIoU"]-exact[1]["mIoU"],
                lo=lower,hi=upper,exact_ms=exact[1]["ms_per_image"],shared_ms=shared[1]["ms_per_image"],
                exact_views_per_image=exact[1]["diagnostics_per_image"],
                shared_views_per_image=shared[1]["diagnostics_per_image"],
                q_rank_correlation=float(spearmanr(weights_a,weights_b).statistic))
    if suite=="object_holdout":
        pilot=load_cell(out/"efficient_study/object_k8_shared/quality/result.json")
        pilot_ids={path for episode in pilot[2] for path in episode["images"]}
        holdout_ids={path for episode in shared[2] for path in episode["images"]}
        assert len(pilot_ids)==504 and len(holdout_ids)==4496 and not pilot_ids.intersection(holdout_ids)
        baseline=out/"efficient_study/object_holdout_mlmp/mlmp/result.json"
        mlmp=load_cell(baseline) if baseline.exists() else None
    else:
        mlmp=timed_mlmp if suite.startswith("object") else None
    if mlmp:
        lo,hi=interval(shared,mlmp)
        result.update(mlmp_mIoU=mlmp[1]["mIoU"],mlmp_ms=mlmp[1]["ms_per_image"],
                      delta_vs_mlmp=shared[1]["mIoU"]-mlmp[1]["mIoU"],mlmp_lo=lo,mlmp_hi=hi)
    rows.append(result)
if rows:
    p=out/"efficient_study.csv"
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
print(len(rows),"verified diagnostic sharing comparisons")
