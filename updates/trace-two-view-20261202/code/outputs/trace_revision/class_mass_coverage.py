"""Separate candidate coverage and class totals in the doubled-pool protocol."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
import json
import sys

import numpy as np

import coverage_transfer as transfer
import tight_budget as tight
import train_budget as base
from analyze import group_contrasts, interval, load_cell
from trace_ovss.method.trace.constants import EPS

OUT = Path(__file__).resolve().parent
RUNS = OUT / "class_mass_coverage_study"
RECIPES = {"coco_object": (5000, 14, 12, 4, .009), **transfer.RECIPES}
MODES = ("clean", "all", "all_matched", "quota_area", "quota_area_matched", "quota_area_confidence")
CONTRASTS = [
    ("all", "clean"), ("all_matched", "all"), ("all_matched", "clean"),
    ("quota_area", "clean"), ("quota_area_matched", "quota_area"),
    ("quota_area_matched", "clean"), ("quota_area_matched", "quota_area_confidence"),
]


def by_image(rows):
    images = defaultdict(list)
    for row in rows:
        images[row["image_idx"]].append(row)
    return tuple(images.values())


def class_totals(rows, canonical, score="reliability"):
    totals = defaultdict(float)
    for row in rows:
        value = row[score]
        if value > EPS:
            totals[canonical[row["class_idx"]]] += value
    return totals


def match_totals(rows, target, canonical, score):
    receiving = class_totals(rows, canonical, score)
    counts = Counter(canonical[row["class_idx"]] for row in rows)
    assert target.keys() <= counts.keys()
    empty = target.keys() - receiving.keys()
    uniform = {label: target[label] / counts[label] for label in empty}
    scale = {label: target[label] / receiving[label] for label in target.keys() & receiving.keys()}
    weighted = []
    for row in rows:
        label = canonical[row["class_idx"]]
        score_weight = row[score] * scale.get(label, 0.) if row[score] > EPS else 0.
        weighted.append(dict(row, reliability=uniform.get(label, score_weight)))
    return weighted, len(uniform)


def quota_shortlist(images, k, canonical):
    selected = []
    for rows in images:
        quota = Counter(canonical[row["class_idx"]] for row in rows[:k])
        for row in sorted(rows, key=lambda candidate: -candidate["area"]):
            label = canonical[row["class_idx"]]
            if quota[label]:
                selected.append(row)
                quota[label] -= 1
        assert not any(quota.values())
    return selected


class MassTRACE(tight.CoverageTRACE):
    def match(self, rows, score):
        output, self.last_mass_fallbacks = match_totals(rows, self.last_mass_reference, self.canonical, score)
        return output

    def evaluate_trace_views(self, images, probabilities, candidates):
        rows = super().evaluate_trace_views(images, probabilities, candidates)
        images = by_image(rows)
        clean = list(chain.from_iterable(items[:self.shortlist] for items in images))
        self.last_probe_rows = images
        self.last_mass_reference = class_totals(clean, self.canonical)
        self.last_mass_fallbacks = 0
        if self.mass_mode == "clean":
            return clean
        if self.mass_mode == "all":
            return rows
        if self.mass_mode == "all_matched":
            return self.match(rows, "reliability")
        quota = quota_shortlist(images, self.shortlist, self.canonical)
        if self.mass_mode == "quota_area":
            return quota
        score = "confidence" if self.mass_mode == "quota_area_confidence" else "reliability"
        return self.match(quota, score)


def mass_profile(mass, reference, has_background):
    total_weight, ref_weight = sum(mass.values()), sum(reference.values())
    assert total_weight > 0 and ref_weight > 0
    shares = {label: value / total_weight for label, value in mass.items()}
    ref = {label: value / ref_weight for label, value in reference.items()}
    return dict(tv=.5 * sum(abs(shares.get(label, 0.) - ref.get(label, 0.)) for label in shares.keys() | ref.keys()),
                concentration=sum(v * v for v in shares.values()), active_classes=len(shares),
                new_class_weight=sum(v for label, v in shares.items() if label not in ref),
                background_weight=shares.get(0, 0.) if has_background else None)


def episode_details(model):
    details = tight.coverage_details(model)
    images = model.last_probe_rows
    reference = model.last_mass_reference
    canonical = model.canonical
    used = class_totals(model.last_candidate_stats, canonical)
    background = model.mass_has_background
    profiles = {"fitted": mass_profile(used, reference, background)}
    if model.mass_mode == "clean":
        for rule in ("reliability", "area"):
            shortlist = chain.from_iterable(sorted(items, key=lambda r: -r[rule])[:model.shortlist]
                                            for items in images)
            profiles[rule] = mass_profile(class_totals(shortlist, canonical), reference, background)
    details["mass_profiles"] = profiles
    details["clean_class_weight"] = dict(reference)
    details["fitted_class_weight"] = dict(used)
    details["mass_uniform_fallbacks"] = model.last_mass_fallbacks
    return details


def run(dataset, name):
    _, _, k, steps, lr = RECIPES[dataset]
    options = dict(policy="all", mass_mode=name, mass_has_background=(dataset != "ade20k"))
    if dataset == "coco_object":
        options.update(group_count=2, shortlist=k, record_candidate_proposals=True)
        base.run("validation", (name, steps, lr, 2 * k, "pooled"), output=RUNS / dataset,
                 trace_class=MassTRACE, trace_options=options, episode_details=episode_details)
    else:
        transfer.run(dataset, name, trace_class=MassTRACE, extra=options, details=episode_details, output=RUNS)


def path(dataset, name):
    folder = f"validation_{name}" if dataset == "coco_object" else name
    return RUNS / dataset / folder / "quality/result.json"


def mlmp_transfer():
    selected = json.loads((tight.RUNS / "selection.json").read_text())["chosen"]["mlmp"]
    trial = tight.cells()[selected]
    sys.argv[:] = [sys.argv[0], "mlmp_transfer", "coco_cd", "mlmp", "--steps", str(trial.steps), "--lr", str(trial.lr)]
    base.evaluate.OUT = RUNS / "coco_cd"
    base.evaluate.run(base.evaluate.parse_args())


def compare_mlmp_transfer(cells):
    p = RUNS / "coco_cd/mlmp_transfer/mlmp/result.json"
    if not p.is_file():
        return
    baseline = load_cell(p)
    chosen = tight.read("validation", json.loads((tight.RUNS / "selection.json").read_text())["chosen"]["mlmp"])
    for key in ("steps", "lr", "vision_outputs", "alpha_cls"):
        assert baseline[0]["method_config"][key] == chosen[0]["method_config"][key]
    rows = []
    for name in ("clean", "all", "quota_area_matched"):
        target = cells[name]
        for key in ("order_sha256", "vocabulary", "queries", "dataset_config"):
            assert baseline[0][key] == target[0][key]
        lo, hi = interval(target, baseline)
        rows.append(dict(mode=name, mlmp_mIoU=baseline[1]["mIoU"], mlmp_ms=baseline[1]["ms_per_image"],
                         mIoU=target[1]["mIoU"], ms=target[1]["ms_per_image"],
                         delta=target[1]["mIoU"] - baseline[1]["mIoU"], lo=lo, hi=hi))
    tight.csv_table("class_mass_coco_cd_mlmp_transfer.csv", rows)


def report(dataset):
    n, batch, k, steps, lr = RECIPES[dataset]
    cells = {name: load_cell(path(dataset, name)) for name in MODES}
    reference = cells["clean"]
    for name in ("clean", "all"):
        prior = (tight.result_path("validation", f"trace_k24_{name}") if dataset == "coco_object"
                 else transfer.result_path(dataset, name))
        previous = load_cell(prior)
        assert previous[0]["order_sha256"] == cells[name][0]["order_sha256"]
        assert [e["fit_mask_sha256"] for e in previous[2]] == [e["fit_mask_sha256"] for e in cells[name][2]]
        np.testing.assert_array_equal(previous[3], cells[name][3])
    rows, profiles = [], []
    for name, c in cells.items():
        protocol, result, episodes, _ = c
        config = protocol["method_config"]
        assert (result["images"], protocol["dataset_config"]["batch_size"]) == (n, batch)
        assert (config["steps"], config["lr"], config["trace_max_regions"], config["group_count"]) == (steps, lr, 2*k, 2)
        assert config["mass_mode"] == name and all(e["steps"] == steps for e in episodes)
        for key in ("order_sha256", "vocabulary", "queries", "dataset_config"):
            assert protocol[key] == reference[0][key]
        for actual, clean in zip(episodes, reference[2], strict=True):
            assert actual["probe_pool_sha256"] == clean["probe_pool_sha256"]
            assert actual["clean_class_weight"] == clean["clean_class_weight"]
            assert actual["diagnostics"] == clean["diagnostics"]
            if name.endswith(("_matched", "_confidence")):
                assert actual["mass_profiles"]["fitted"]["tv"] < 1e-6
        for profile, columns in episodes[0]["mass_profiles"].items():
            means = {key: float(np.mean([e["mass_profiles"][profile][key] for e in episodes])) if val is not None else None
                     for key, val in columns.items()}
            profiles.append(dict(dataset=dataset, mode=name, profile=profile, **means))
        rows.append(dict(dataset=dataset, mode=name, images=n, mIoU=result["mIoU"], ms=result["ms_per_image"],
                         peak_mib=result["peak_mib"], token_fraction=sum(e["tokens_fit"] for e in episodes) /
                         sum(e["tokens_available"] for e in episodes),
                         replaced_per_image=sum(e["fitted_outside_clean_shortlist"] for e in episodes) / n,
                         uniform_fallbacks=sum(e.get("mass_uniform_fallbacks", 0) for e in episodes)))

    for a, b in (("all", "all_matched"), ("quota_area", "quota_area_matched"),
                 ("quota_area_matched", "quota_area_confidence")):
        assert [e["fit_mask_sha256"] for e in cells[a][2]] == [e["fit_mask_sha256"] for e in cells[b][2]]
    comparisons = []
    for a, b in CONTRASTS:
        lo, hi = interval(cells[a], cells[b])
        comparisons.append(dict(dataset=dataset, left=a, right=b, delta=cells[a][1]["mIoU"] - cells[b][1]["mIoU"], lo=lo, hi=hi))
    for suffix, data in (("", rows), ("_profiles", profiles), ("_contrasts", comparisons)):
        tight.csv_table(f"class_mass_coverage_{dataset}{suffix}.csv", data)
    if dataset == "coco_cd":
        compare_mlmp_transfer(cells)
        conditions = (("all_matched", "all"), ("quota_area_matched", "clean"),
                      ("quota_area_matched", "quota_area_confidence"))
        subgroup = [dict(left=a, right=b, **row) for a, b in conditions
                    for row in group_contrasts(cells[a], cells[b])]
        tight.csv_table("class_mass_coco_cd_group_controls.csv", subgroup)
    for row in comparisons:
        print(row, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=RECIPES)
    parser.add_argument("mode", choices=(*MODES, "mlmp-transfer", "report"))
    args = parser.parse_args()
    if args.mode == "report":
        report(args.dataset)
    elif args.mode == "mlmp-transfer":
        assert args.dataset == "coco_cd"
        mlmp_transfer()
    else:
        run(args.dataset, args.mode)
