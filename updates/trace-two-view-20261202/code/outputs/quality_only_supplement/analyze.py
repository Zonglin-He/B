"""Validate completed cells, compare paired outcomes, and audit candidate matches."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import math

import numpy as np
from scipy.stats import spearmanr

from summarize import mean_iou

OUT = Path(__file__).resolve().parent
DRAWS = 4000


def load_cell(path):
    protocol = json.loads(path.with_name("protocol.json").read_text())
    result = json.loads(path.read_text())
    rows = [json.loads(line) for line in path.with_name("episodes.jsonl").read_text().splitlines()]
    assert len(rows) == result["episodes"]
    images = [im for row in rows for im in row["images"]]
    assert len(set(images)) == len(images) == protocol["images"] == result["images"]
    counts = np.array([r["counts"] for r in rows])
    assert np.all(counts[:, 0] <= counts[:, 1])
    assert math.isclose(result["mIoU"], float(mean_iou(counts.sum(axis=0))))
    return protocol, result, rows, counts


def interval(reference, other):
    ref_protocol, ref_result, ref_episodes, ref_counts = reference
    base_protocol, base_result, base_episodes, base_counts = other
    assert ref_protocol["order_sha256"] == base_protocol["order_sha256"]
    for ref, base in zip(ref_episodes, base_episodes, strict=True):
        assert ref["images"] == base["images"]
        if all("candidate_sha256" in x for x in (ref, base)):
            if ref_result["arm"]!="quality_small_k" and base_result["arm"]!="quality_small_k":
                assert ref["candidate_sha256"] == base["candidate_sha256"]
    n = len(ref_counts)
    weights = np.random.default_rng(2701).multinomial(n, np.full(n, 1/n), DRAWS).astype(np.float64)
    def sample(counts):
        return mean_iou((weights @ counts.reshape(n, -1)).reshape(DRAWS, *counts.shape[1:]))
    delta = sample(ref_counts) - sample(base_counts)
    assert np.isfinite(delta).all()
    return np.quantile(delta, [0.025, 0.975]).tolist()


def group_contrasts(reference, other):
    groups = ("0", "1", "2", "3")
    labels = (1, 1, 2, 2)
    if not all(g in other[1]["groups"] and g in reference[1]["groups"] for g in groups):
        return []
    n = len(reference[2])
    bootstrap = np.random.default_rng(2701).multinomial(n, np.full(n, 1/n), DRAWS)

    def calculate(cell):
        stats = np.array([[[e["groups"].get(g, [[0]*3, [0]*3])[j][label]
                            for j in range(2)] for g,label in zip(groups,labels)] for e in cell[2]])
        estimates = stats.sum(axis=0)
        simulated = (bootstrap @ stats.reshape(n,-1)).reshape(DRAWS,4,2)
        def ratio(x):
            i,u = x[...,0],x[...,1]
            return np.divide(i,u,out=np.full(i.shape,np.nan),where=u>0)*100
        return ratio(estimates), ratio(simulated)

    ref_point, ref_dist = calculate(reference)
    other_point, other_dist = calculate(other)
    contrasts = []
    group_points = dict(zip(groups,ref_point-other_point))
    group_dists = dict(zip(groups,(ref_dist-other_dist).T))
    group_points["worst"] = min(ref_point)-min(other_point)
    group_dists["worst"] = ref_dist.min(axis=1)-other_dist.min(axis=1)
    for g,value in group_points.items():
        finite = np.isfinite(group_dists[g])
        if finite.any():
            lo,hi = np.quantile(group_dists[g][finite],[0.025,0.975])
            contrasts.append(dict(group=g,delta_quality_minus_arm_fg_iou=value,ci95_lower=lo,ci95_upper=hi,
                                  undefined_draws=int((~finite).sum())))
    return contrasts


def write_csv(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    path = OUT / name
    tmp = path.with_suffix(".part")
    with tmp.open("w", newline="") as sf:
        writer = csv.DictWriter(sf, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def candidate_audit(rows):
    all_rows = [dict(x, episode=i) for i, ep in enumerate(rows) for x in ep.get("candidates", [])]
    strata = defaultdict(list)
    for r in all_rows:
        r["purity"] = r["initial_correct"]/r["n_valid"]
        if r["initial_correct"] == 0:
            continue
        key = (r["cls"], int(math.log2(r["area"])), min(19,int(r["kappa"]/0.05)),
               min(9,int(r["purity"]/0.10)))
        strata[key].append(r)
    paired = []
    for records in strata.values():
        order = sorted(records, key=lambda x:x["weight"])
        n = len(order)//4
        if n and order[n-1]["weight"] < order[-n]["weight"]:
            paired.extend(zip(order[:n], order[-n:]))
    if not paired:
        return None
    flat = [r for item in paired for r in item]
    ids = sorted({r["episode"] for r in flat})
    index = {name:i for i,name in enumerate(ids)}
    by_episode = np.zeros((len(ids),2,2),dtype=int)
    for pair in paired:
        for arm, r in enumerate(pair):
            by_episode[index[r["episode"]],arm] += [r["correct_to_wrong"], r["initial_correct"]]
    points = by_episode.sum(axis=0)
    arm_rate = 100 * points[:,0]/points[:,1]
    rng = np.random.default_rng(2701)
    weights = rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),DRAWS).astype(float)
    totals = (weights @ by_episode.reshape(len(ids),4)).reshape(DRAWS,2,2)
    valid = (totals[:,:,1]>0).all(axis=1)
    rates = 100 * totals[valid,:,0]/totals[valid,:,1]
    ci = np.quantile(rates[:,0]-rates[:,1],[0.025,0.975])
    balance = {}
    for k in ("kappa","area","purity","weight"):
        values = np.array([[pair[0][k],pair[1][k]] for pair in paired])
        balance[k] = values.mean(axis=0).tolist()
    return dict(candidates=len(all_rows), eligible=sum(map(len,strata.values())),
                pairs=len(paired), coverage=2*len(paired)/len(all_rows),
                images=len({r["image"] for r in flat}), episodes=len(ids),
                low_correct_to_wrong_pct=arm_rate[0], high_correct_to_wrong_pct=arm_rate[1],
                low_minus_high_pp=float(arm_rate[0]-arm_rate[1]), ci95=ci.tolist(),
                balance=balance, undefined_draws=int((~valid).sum()))


def rank_agreement(ref, other):
    rows_a, rows_b = ref[2], other[2]
    for a,b in zip(rows_a,rows_b,strict=True):
        assert a["images"]==b["images"] and a["candidate_sha256"]==b["candidate_sha256"]
    w1 = np.concatenate([r["weights"] for r in rows_a])
    w2 = np.concatenate([r["weights"] for r in rows_b])
    assert len(w1)==len(w2)
    return dict(spearman=float(spearmanr(w1,w2).statistic), candidates=len(w1))


def verify_backbone_calibration(cells):
    for dataset in ("coco_cd", "voc21"):
        eval_cells = [cells.get((f"backbone_{dataset}", arm)) for arm in ("quality", "mlmp")]
        for arm, evaluation in zip(("quality", "mlmp"), eval_cells, strict=True):
            if evaluation is None:
                continue
            record = json.loads((OUT/"backbone_calibration"/f"{dataset}_{arm}.json").read_text())
            choice = record["selected"]
            assert all(evaluation[0]["method_config"][k] == choice[k] for k in ("lr", "steps"))
            assert choice == max(record["trials"], key=lambda r:(r["mIoU"],-r["slot"]))
            eval_ids = {p for row in evaluation[2] for p in row["images"]}
            calibration_ids = None
            for trial in record["trials"]:
                calibration = cells[(f"tune_{dataset}_{trial['slot']}",arm)]
                ids = {p for row in calibration[2] for p in row["images"]}
                assert not eval_ids.intersection(ids)
                if calibration_ids is None:
                    calibration_ids = ids
                assert ids == calibration_ids
        if all(eval_cells):
            for slot in range(4):
                a,b = (cells[(f"tune_{dataset}_{slot}",arm)][0] for arm in ("quality","mlmp"))
                assert a["order_sha256"] == b["order_sha256"]


def paired_main_table(cells, intervals):
    suites = ("fair_voc20", "mechanism_voc21", "fair_pc59", "fair_pc60", "mechanism_obj",
              "fair_coco_stuff", "matched_cd_b28", "heldout_wb_b16")
    rows = []
    for suite in suites:
        if (suite,"quality") not in cells or (suite,"mlmp") not in cells:
            continue
        quality, mlmp = (cells[(suite,a)] for a in ("quality","mlmp"))
        config, result = quality[:2]
        contrast = intervals[(suite,"mlmp")]
        rows.append(dict(dataset=result["dataset"],images=result["images"],
                         shared_batch_size=config["dataset_config"]["batch_size"],
                         quality_mIoU=result["mIoU"],mlmp_mIoU=mlmp[1]["mIoU"],
                         **{k:contrast[k] for k in ("delta_quality_minus_arm","ci95_lower","ci95_upper")},
                         order_sha256=config["order_sha256"]))
    return rows


def main():
    cells = {}
    rows, group_rows, audits = [], [], {}
    for path in sorted(OUT.glob("*/*/result.json")):
        suite = path.parent.parent.name
        if suite.startswith("smoke"):
            continue
        cell = load_cell(path)
        protocol, r, records, _ = cell
        cells[(suite,r["arm"])] = cell
        selected = {k:v for k,v in r.items() if k not in ("counts","groups","context_groups","transitions")}
        rows.append(dict(suite=suite, **selected))
        for g, value in r["groups"].items():
            group_rows.append(dict(suite=suite,arm=r["arm"],group=g,
                                   **{k:v for k,v in value.items() if k!="counts"}))
        for g, value in r["context_groups"].items():
            group_rows.append(dict(suite=suite,arm=r["arm"],group=g,**value))
        if protocol.get("candidate_audit"):
            audits[suite] = candidate_audit(records)
    paired, paired_groups = [], []
    for (suite,arm), cell in cells.items():
        key = (suite, "quality")
        if arm == "quality" or key not in cells:
            continue
        ref = cells[key]
        lo, hi = interval(ref,cell)
        paired.append(dict(suite=suite,comparison_arm=arm,images=ref[1]["images"],
                           delta_quality_minus_arm=ref[1]["mIoU"]-cell[1]["mIoU"],ci95_lower=lo,ci95_upper=hi))
        if arm in {"mlmp","tpt","tent"}:
            paired_groups.extend(dict(suite=suite,comparison_arm=arm,**item)
                                 for item in group_contrasts(ref,cell))
    for suite in ("budget_obj_k3_s4","budget_obj_k4_s4"):
        if (suite,"quality") in cells and ("budget_obj","mlmp") in cells:
            ref, mlmp = cells[(suite,"quality")], cells[("budget_obj","mlmp")]
            lo,hi = interval(ref,mlmp)
            paired.append(dict(suite=suite,comparison_arm="mlmp",images=ref[1]["images"],
                               delta_quality_minus_arm=ref[1]["mIoU"]-mlmp[1]["mIoU"],
                               ci95_lower=lo,ci95_upper=hi))
    rank = []
    for suite, control_suite in (("audit_cd", "mechanism_cd"), ("perturb_coco_cd", "perturb_coco_cd"),
                                 ("perturb_coco_object", "perturb_coco_object")):
        if (suite, "quality") not in cells:
            continue
        ref = cells[(suite,"quality")]
        for arm in ("noise","mask","color"):
            key=(control_suite,arm)
            if key in cells and all("weights" in r for r in cells[key][2]):
                rank.append(dict(suite=control_suite,arm=arm,**rank_agreement(ref,cells[key])))
    verify_backbone_calibration(cells)
    intervals = {(row["suite"],row["comparison_arm"]):row for row in paired}
    write_csv("matched_main.csv",paired_main_table(cells,intervals))
    write_csv("results.csv",rows)
    write_csv("paired_deltas.csv",paired)
    write_csv("paired_groups.csv",paired_groups)
    write_csv("groups.csv",group_rows)
    write_csv("perturbation_ranks.csv",rank)
    (OUT/"candidate_audit.json").write_text(json.dumps(audits,indent=2,allow_nan=False)+"\n")
    print(f"Validated {len(cells)} full or planned-subset cells, {len(paired)} paired contrasts and {len(audits)} candidate audits.")


if __name__=="__main__":
    main()
