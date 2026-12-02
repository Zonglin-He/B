"""Compare latency-calibrated objectives and test candidate coverage on COCO Object."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import json
import subprocess
import sys

import group_budget as groups
import train_budget as base
from analyze import interval, load_cell

OUT = Path(__file__).resolve().parent
RUNS = OUT / "tight_budget_study"
CAP_RATIO = .70


@dataclass(frozen=True)
class Cell:
    name: str
    steps: int
    lr: float
    groups: int | None = None
    regions: int | None = None
    policy: str = "all"
    shortlist: int = 12


MLMP = [Cell(f"mlmp_s{s}_r{r}", s, r / 1000) for s in (5, 6) for r in (2, 4, 6, 9)]
CONFIDENCE = [Cell(f"conf_s{s}_r{r}", s, r / 1000, 0, 12)
              for s in (5, 6) for r in (4, 6, 9, 14)]
REFERENCE = Cell("trace_g2_s4_r9", 4, .009, 2, 12)
TRACE = [REFERENCE, Cell("trace_g2_s4_r6", 4, .006, 2, 12),
         Cell("trace_g2_s4_r14", 4, .014, 2, 12),
         Cell("trace_g1_s5_r9", 5, .009, 1, 12),
         Cell("trace_g1_s5_r14", 5, .014, 1, 12),
         Cell("trace_k24_all", 4, .009, 2, 24),
         Cell("trace_k24_quality", 4, .009, 2, 24, "quality"),
         Cell("trace_k24_area", 4, .009, 2, 24, "area")]
GRID = {"mlmp": MLMP, "confidence": CONFIDENCE, "trace": TRACE}
HIGHER_LR = {
    "mlmp": [Cell(f"mlmp_s{s}_r14", s, .014) for s in (5, 6)],
    "confidence": [Cell(f"conf_s{s}_r20", s, .020, 0, 12) for s in (5, 6)],
    "trace": [Cell("trace_g2_s4_r20", 4, .020, 2, 12), Cell("trace_g1_s5_r20", 5, .020, 1, 12)],
}
CONTROLS = [Cell("trace_k24_clean", 4, .009, 2, 24, "clean"),
            Cell("trace_k24_quality_conf", 4, .009, 2, 24, "quality_conf"),
            Cell("conf_k24_matched", 4, .009, 0, 24),
            Cell("conf_k24_area_matched", 4, .009, 0, 24, "area")]


class CoverageTRACE(groups.FixedGroupsTRACE):
    def evaluate_trace_views(self, images, probabilities, candidates):
        rows = super().evaluate_trace_views(images, probabilities, candidates)
        if self.policy == "all":
            return rows
        by_image = defaultdict(list)
        for row in rows:
            by_image[row["image_idx"]].append(row)

        selected = []
        for batch in by_image.values():
            if self.policy in {"quality", "quality_conf"}:
                batch.sort(key=lambda row: -row["reliability"])
            elif self.policy == "area":
                batch.sort(key=lambda row: -row["area"])
            picked = batch[:self.shortlist]
            if self.policy == "quality_conf":
                picked = [dict(row, reliability=row["confidence"]) for row in picked]
            selected.extend(picked)
        return selected


def cells():
    return {cell.name: cell for grid in (*GRID.values(), *HIGHER_LR.values(), CONTROLS) for cell in grid}


def result_path(phase, name):
    arm = "mlmp" if name.startswith("mlmp") else "quality"
    return RUNS / f"{phase}_{name}" / arm / "result.json"


def region_id(row):
    return row["batch_idx"], row["class_idx"], row["component_idx"]


def coverage_details(model):
    if not isinstance(model, CoverageTRACE):
        return {}
    proposed = defaultdict(list)
    for row in model.last_candidate_proposals:
        proposed[row["image_idx"]].append(row)
    baseline = {region_id(row) for rows in proposed.values() for row in rows[:model.shortlist]}
    pool = [row for rows in proposed.values() for row in rows[:model.trace_max_regions]]
    selected = model.last_candidate_stats

    def digest(rows):
        sha = hashlib.sha256()
        for row in sorted(rows, key=region_id):
            sha.update(repr(region_id(row)).encode())
            sha.update(row["region"].tobytes())
        return sha.hexdigest()

    assert {region_id(row) for row in selected} <= {region_id(row) for row in pool}
    return dict(fit_mask_sha256=digest(selected), probe_pool_sha256=digest(pool),
                tokens_fit=sum(row["area"] for row in selected),
                tokens_available=sum(row["area"] for rows in proposed.values() for row in rows),
                fitted_outside_clean_shortlist=sum(region_id(row) not in baseline for row in selected))


def run(phase, name):
    cell = cells()[name]
    is_mlmp = name.startswith("mlmp")
    options = None if is_mlmp else dict(group_count=cell.groups, policy=cell.policy, shortlist=cell.shortlist)
    if options is not None and phase == "validation":
        options["record_candidate_proposals"] = True
    if is_mlmp:
        allocation = "none"
    else:
        allocation = "pooled"
    base.run(phase, (name, cell.steps, cell.lr, cell.regions, allocation), output=RUNS,
             trace_class=CoverageTRACE, trace_options=options,
             episode_details=coverage_details if phase == "validation" else None)


def read(phase, name):
    cell = cells()[name]
    data = load_cell(result_path(phase, name))
    protocol, result, episodes, _ = data
    config = protocol["method_config"]
    assert (config["settings_id"], config["phase"], config["steps"], config["lr"]) == (
        name, phase, cell.steps, cell.lr)
    assert config.get("trace_max_regions") == cell.regions
    assert result["images"] == (560 if phase == "calibration" else 5000)
    assert protocol["dataset_config"]["batch_size"] == 14
    assert all(e["steps"] == cell.steps for e in episodes)
    if cell.groups is not None:
        assert (config["group_count"], config["policy"], config["shortlist"]) == (
            cell.groups, cell.policy, cell.shortlist)
        for episode in episodes:
            n = len(episode["images"])
            assert episode["diagnostics"] <= 2 * cell.groups * n
            cap = cell.regions if cell.policy == "all" else cell.shortlist
            assert episode["selected_candidates"] <= cap * n
    return data


def same_split(a, b):
    for field in ("order_sha256", "vocabulary", "queries", "dataset_config"):
        assert a[0][field] == b[0][field]
    assert a[0]["method_config"]["training_manifest_sha256"] == b[0]["method_config"]["training_manifest_sha256"]


def stats(name, data):
    cell = cells()[name]
    r = data[1]
    observed = [e for e in data[2] if "fit_mask_sha256" in e]
    return dict(setting=name, steps=cell.steps, lr=cell.lr, groups=cell.groups, regions=cell.regions,
                policy=cell.policy, images=r["images"], mIoU=r["mIoU"], ms=r["ms_per_image"],
                probes=r["diagnostics_per_image"], peak_mib=r["peak_mib"],
                fitted_regions_per_image=r["selected_candidates"] / r["images"],
                fitted_token_fraction=(sum(e["tokens_fit"] for e in observed) /
                                       sum(e["tokens_available"] for e in observed)) if observed else None,
                outside_top12_per_image=(sum(e["fitted_outside_clean_shortlist"] for e in observed) /
                                         r["images"]) if observed else None)


def choose():
    native = load_cell(base.result_path("calibration", base.NATIVE))
    cap = CAP_RATIO * native[1]["ms_per_image"]
    evaluated, selected = {}, {}
    for family, grid in GRID.items():
        observations = []
        for cell in (*grid, *HIGHER_LR[family]):
            data = read("calibration", cell.name)
            same_split(data, native)
            observations.append(stats(cell.name, data))
        eligible = [r for r in observations if r["ms"] <= cap]
        assert eligible, f"No eligible point for {family} at {cap:.2f} ms/image"
        selected[family] = max(eligible, key=lambda r: (r["mIoU"], -r["ms"]))["setting"]
        evaluated[family] = observations

    # Choose an extra coverage configuration using only the training comparisons.
    candidates = [r for r in evaluated["trace"] if r["regions"] == 24 and r["ms"] <= cap]
    if not candidates:
        candidates = [r for r in evaluated["trace"] if r["regions"] == 24]
    coverage_choice = max(candidates, key=lambda r: (r["mIoU"], -r["ms"]))["setting"]
    receipt = dict(cap=cap, cap_ratio=CAP_RATIO, native_setting=base.NATIVE, chosen=selected,
                   coverage_choice=coverage_choice, evaluated=evaluated)
    path = RUNS / "selection.json"
    if path.is_file():
        assert json.loads(path.read_text()) == receipt
    else:
        base.evaluate.atomic_json(path, receipt)
    print(f"Selected at {cap:.3f} ms/image", selected, "coverage", coverage_choice, flush=True)
    return receipt


def validation_names(receipt):
    return list(dict.fromkeys((
        *receipt["chosen"].values(), REFERENCE.name, receipt["coverage_choice"],
        "trace_k24_all", "trace_k24_clean", "trace_k24_quality", "trace_k24_quality_conf", "trace_k24_area",
        "conf_k24_matched",
    )))


def compare(left, right, tested):
    a, b = tested[left], tested[right]
    same_split(a, b)
    lo, hi = interval(a, b)
    timing = groups.timing_delta(a, b)
    return dict(left=left, right=right, delta=a[1]["mIoU"] - b[1]["mIoU"], lo=lo, hi=hi,
                ms_delta=timing["delta_ms_vs_grouped"], ms_lo=timing["lo_ms_vs_grouped"],
                ms_hi=timing["hi_ms_vs_grouped"])


def csv_table(filename, rows):
    with (OUT / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report():
    receipt = choose()
    named = receipt["chosen"]
    tested = {name: read("validation", name) for name in validation_names(receipt)}
    wider = (receipt["coverage_choice"], "trace_k24_all", "trace_k24_clean", "trace_k24_quality",
             "trace_k24_quality_conf", "conf_k24_matched")
    probe_pools = {tuple(e["probe_pool_sha256"] for e in tested[name][2]) for name in wider}
    assert len(probe_pools) == 1
    for a, b in ((REFERENCE.name, "trace_k24_clean"), ("trace_k24_quality", "trace_k24_quality_conf"),
                 ("trace_k24_all", "conf_k24_matched")):
        assert [e["fit_mask_sha256"] for e in tested[a][2]] == [e["fit_mask_sha256"] for e in tested[b][2]]
    comparisons = list(dict.fromkeys((
        (named["trace"], named["mlmp"]), (named["trace"], named["confidence"]),
        (REFERENCE.name, named["mlmp"]), (receipt["coverage_choice"], REFERENCE.name),
        ("trace_k24_clean", REFERENCE.name), ("trace_k24_quality", "trace_k24_clean"),
        ("trace_k24_quality", "trace_k24_quality_conf"), ("trace_k24_quality", REFERENCE.name),
        ("trace_k24_all", REFERENCE.name), ("trace_k24_all", "trace_k24_quality"),
        ("trace_k24_all", "trace_k24_clean"), ("trace_k24_all", "conf_k24_matched"),
    )))
    if "trace_k24_area" in tested:
        comparisons.extend(("trace_k24_area", alternative)
                           for alternative in ("trace_k24_clean", "trace_k24_quality", "trace_k24_all"))
    area_conf = "conf_k24_area_matched"
    if result_path("validation", area_conf).is_file():
        tested[area_conf] = read("validation", area_conf)
        for field in ("probe_pool_sha256", "fit_mask_sha256"):
            assert [e[field] for e in tested[area_conf][2]] == [e[field] for e in tested["trace_k24_area"][2]]
        comparisons.append(("trace_k24_area", area_conf))
    csv_table("tight_budget_calibration.csv", [dict(row, family=key, within_cap=row["ms"] <= receipt["cap"])
                                               for key, values in receipt["evaluated"].items() for row in values])
    csv_table("tight_budget_validation.csv", [stats(name, run) for name, run in tested.items()])
    contrasts = [compare(a, b, tested) for a, b in comparisons]
    old_mlmp = groups.reference("validation", groups.MLMP)
    contrasts.append(compare(named["mlmp"], groups.MLMP, tested | {groups.MLMP: old_mlmp}))
    csv_table("tight_budget_contrasts.csv", contrasts)
    for row in contrasts:
        print(row)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("grid", "run", "select", "validation-grid", "report"))
    parser.add_argument("phase", nargs="?", choices=("calibration", "validation"))
    parser.add_argument("name", nargs="?")
    args = parser.parse_args()
    if args.operation == "grid":
        for matched in zip(*GRID.values(), strict=True):
            for trial in matched:
                print(trial.name)
    elif args.operation == "run":
        run(args.phase, args.name)
    elif args.operation == "select":
        # Added before opening validation after five-step MLMP improved at the grid boundary.
        for bundle in zip(*HIGHER_LR.values(), strict=True):
            for cell in bundle:
                if not result_path("calibration", cell.name).is_file():
                    subprocess.run([sys.executable, "-u", __file__, "run", "calibration", cell.name], check=True)
        choose()
    elif args.operation == "validation-grid":
        for name in validation_names(json.loads((RUNS / "selection.json").read_text())):
            print(name)
    else:
        report()


if __name__ == "__main__":
    main()
