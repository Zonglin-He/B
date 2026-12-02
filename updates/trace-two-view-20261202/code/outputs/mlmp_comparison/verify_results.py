"""Verify data coverage and aggregate the side-by-side main-table measurements."""
import json
from pathlib import Path
import numpy as np

out = Path(__file__).resolve().parent
val = set(Path("data/VOCdevkit/VOC2012/ImageSets/Segmentation/val.txt").read_text().split())
trial_reports = []
for seed in range(3):
    reports = [json.loads((out/f"{m}_trial{seed}.json").read_text()) for m in ("mlmp","trace")]
    assert all(r["seed"]==seed and r["images"]==1449 and r["steps"]==10 and r["batch_size"]==2 for r in reports)
    assert reports[0]["order_sha256"] == reports[1]["order_sha256"]
    parts = [list(map(json.loads,(out/f"{m}_trial{seed}.jsonl").read_text().splitlines())) for m in ("mlmp","trace")]
    assert len(parts[0]) == len(parts[1]) == 725
    rows = []
    for left,right in zip(*parts):
        assert left["ids"] == right["ids"]
        rows.append({**left,**right})
    ids = [x for r in rows for x in r["ids"]]
    assert len(ids) == len(set(ids)) == len(val) and set(ids)==val
    scores = {}
    cumulative = {}
    for key in ("mlmp","trace","trace_cls"):
        n=np.array([r[key]["intersection"] for r in rows])
        d=np.array([r[key]["union"] for r in rows])
        score=(n.sum(0)/d.sum(0)).mean()*100
        recorded=(reports[0] if key=="mlmp" else reports[1])["scores"][key]["mIoU"]
        assert abs(score-recorded)<=0.00501
        cumulative[key]=(n,d)
        scores[key]=float(score)
    first=rows[0]["trace_cls"]
    if seed==0:
        reference=json.loads((out/"cli_smoke/voc20/summary.json").read_text())
        nu=np.array(first["intersection"])
        de=np.array(first["union"])
        assert abs(np.mean(nu[de>0]/de[de>0])*100-reference["mIoU_mean"])<0.00501
    # The three trials reuse images. Report a paired interval for each trial separately.
    rng=np.random.default_rng(20261130)
    intervals={key:[] for key in ("trace","mlmp")}
    for _ in range(20):
        idx=rng.integers(len(rows),size=(100,len(rows)))
        boot={}
        for key,(n,d) in cumulative.items():
            boot[key]=(n[idx].sum(1)/d[idx].sum(1)).mean(1)*100
        for other in intervals:
            intervals[other].extend(boot["trace_cls"]-boot[other])
    trial_reports.append(dict(seed=seed, scores=scores, paired_95={k:np.percentile(v,[2.5,97.5]).tolist() for k,v in intervals.items()}))
summary={key:dict(mean=float(np.mean([t["scores"][key] for t in trial_reports])),
                  std=float(np.std([t["scores"][key] for t in trial_reports]))) for key in trial_reports[0]["scores"]}
(out/"verified.json").write_text(json.dumps(dict(trials=trial_reports,summary=summary),indent=2)+"\n")
print(summary)
