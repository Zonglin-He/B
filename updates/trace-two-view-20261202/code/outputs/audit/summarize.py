"""Aggregate pixel counts per dataset and compute paired batch bootstrap intervals."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent
KEYS = ("intersection", "predicted", "target")
VARIANTS = ("frozen", "uniform", "confidence", "short", "full")

def miou(counts):
    match, pred, target = np.moveaxis(counts, -2, 0)
    union = pred + target - match
    ratios = np.divide(match, union, out=np.full(match.shape, np.nan), where=union>0)
    return np.nanmean(ratios, axis=-1)*100

def summarize(path):
    meta, *rows = map(json.loads, path.read_text().splitlines())
    extra = path.with_name(path.stem + "_extra.jsonl")
    if extra.exists():
        extra_meta, *extra_rows = map(json.loads, extra.read_text().splitlines())
        assert meta == extra_meta and len(rows) == len(extra_rows)
        for row, other in zip(rows, extra_rows):
            assert row["images"] == other["images"] and row["batch_index"] == other["batch_index"]
            row["results"].update(other["results"])
    n = len(rows)
    idx = np.random.default_rng(2701).integers(n, size=(2000,n))
    metrics, bootstrap, times, groups = {}, {}, {}, {}
    n_images = sum(len(r["images"]) for r in rows)
    test_variants = list(VARIANTS)
    test_variants.extend(v for v in ("no_residual_penalty", "k8", "k8_short") if v in rows[0]["results"])
    for v in test_variants:
        values = [r["results"][v] for r in rows]
        stats = np.array([[r[k] for k in KEYS] for r in values])
        metrics[v] = float(miou(stats.sum(axis=0)))
        bootstrap[v] = miou(stats[idx].sum(axis=1))
        times[v] = sum(r["seconds"] for r in values)*1000/n_images
        if "groups" in values[0]:
            groups[v] = {}
            for g in "0123":
                groupcounts = np.sum([[r["groups"][g][k] for k in KEYS]
                                      for r in values if g in r["groups"]],axis=0)
                bird_class = 1 + int(g)//2
                a, b, c = groupcounts[:, bird_class]
                groups[v][g] = dict(mIoU=float(miou(groupcounts)), bird_IoU=float(100*a/(b+c-a)))
    differences = {}
    for name in (v for v in test_variants if v != "full"):
        diff = bootstrap["full"] - bootstrap[name]
        differences[name] = [metrics["full"]-metrics[name],*np.percentile(diff,[2.5,97.5]).tolist()]
    regions = [s for row in rows for s in row["results"]["full"]["regions"]]
    labeled = [s for s in regions if s["purity"] is not None]
    thing = [s for s in regions if s["role"] == "thing"]
    diagnostic = dict(total=len(regions), with_label=len(labeled),
                      thing=len(thing), dominance_active=sum(s["dominance"]>0 for s in thing),
                      views=sum(r["results"]["full"]["views"] for r in rows),
                      purity_spearman={k:float(spearmanr([s[k] for s in labeled],
                                           [s["purity"] for s in labeled]).statistic)
                                       for k in ("confidence","rho")})
    return dict(images=n_images, batches=n, metrics=metrics, milliseconds_per_image=times,
                full_minus_control=differences, diagnostics=diagnostic, groups=groups,
                present_gt_classes=int((stats.sum(axis=0)[2]>0).sum()), class_count=len(meta["classes"]))

if __name__ == "__main__":
    results = {p.stem:summarize(p) for p in sorted(OUT.glob("*_117.jsonl"))}
    (OUT/"results.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    print(json.dumps(results,indent=2))
