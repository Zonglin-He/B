"""Calibrate fixed-group diagnostic sharing and matched no-probe controls."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import csv
import json

import numpy as np
from scipy.ndimage import binary_dilation

import train_budget as base
from analyze import interval, load_cell

OUT = Path(__file__).resolve().parent
RUNS = OUT / "group_budget_study"
GRID = [
    ("g2_s8_r6", 2, 8, .006),
    ("g2_s7_r6", 2, 7, .006),
    ("g2_s8_r45", 2, 8, .0045),
    ("g2_s8_r9", 2, 8, .009),
    ("g3_s7_r6", 3, 7, .006),
    ("g3_s6_r6", 3, 6, .006),
    ("g1_s9_r6", 1, 9, .006),
    ("g1_s8_r6", 1, 8, .006),
]
CONFIDENCE = [
    ("conf_s10_r45", 0, 10, .0045),
    ("conf_s10_r6", 0, 10, .006),
    ("conf_s11_r6", 0, 11, .006),
    ("conf_s12_r6", 0, 12, .006),
    ("conf_s9_r6", 0, 9, .006),
    ("conf_s11_r45", 0, 11, .0045),
    ("conf_s10_r9", 0, 10, .009),
    ("conf_s11_r9", 0, 11, .009),
]
MLMP = "mlmp_s10_r4"
PREVIOUS = "trace_k12_s4_r6"


def fixed_partitions(candidates, slots, canonical):
    """Minimize protected area and proximity while assigning every mask."""
    patches = defaultdict(list)
    for index, row in enumerate(candidates):
        patches[row["batch_idx"]].append(index)
    for patch, indices in patches.items():
        masks = np.stack([candidates[i]["region"] for i in indices])
        if slots == 1:
            yield patch, masks.any(axis=0), indices
            continue
        flat = masks.reshape(len(indices), -1)
        areas = flat.sum(axis=-1)
        query = np.array([canonical[candidates[i]["class_idx"]] for i in indices])
        neighbor = np.stack([binary_dilation(mask, iterations=2).ravel() for mask in masks])
        contact = (neighbor.astype(np.float32) @ flat.T) / areas[None, :]
        interference = (contact + contact.T) / 2.0 + 0.25 * (query[:, None] == query)
        groups = [[] for _ in range(min(len(indices), slots))]
        total_area = np.zeros(len(groups))
        cost = np.zeros((len(groups), len(indices)))
        for rank, i in enumerate(np.argsort(-areas, kind="stable")):
            group = rank if rank < len(groups) else np.argmin(cost[:, i] + total_area / flat.shape[1])
            groups[group].append(i)
            total_area[group] += areas[i]
            cost[group] += interference[i]
        for group in groups:
            yield patch, masks[group].any(axis=0), [indices[i] for i in group]


class FixedGroupsTRACE(base.CalibratedTRACE):
    def probe_groups(self, candidates):
        if self.group_count == -1:
            return super().probe_groups(candidates)
        return list(fixed_partitions(candidates, self.group_count, self.canonical))

    def evaluate_trace_views(self, images, probabilities, candidates):
        if self.group_count == 0:
            self.coverage(candidates)
            return [dict(row, reliability=row["confidence"]) for row in candidates]
        return super().evaluate_trace_views(images, probabilities, candidates)


def run(phase, setting):
    name, groups, steps, lr = setting
    base.run(phase, (name, steps, lr, 12, "pooled"), output=RUNS,
             trace_class=FixedGroupsTRACE, trace_options=dict(group_count=groups))


def result_path(phase, name):
    return RUNS / f"{phase}_{name}/quality/result.json"


def reference(phase, name):
    return load_cell(base.result_path(phase, name))


def observation(phase, setting, mlmp):
    name, groups, steps, lr = setting
    row = load_cell(result_path(phase, name))
    config = row[0]["method_config"]
    assert config["settings_id"] == name and config["phase"] == phase
    assert config["steps"] == steps and config["lr"] == lr and config["group_count"] == groups
    assert config["trace_max_regions"] == 12 and config["allocation"] == "pooled"
    assert all(e["steps"] == steps for e in row[2])
    assert row[1]["images"] == mlmp[1]["images"] == (560 if phase == "calibration" else 5000)
    for key in ("dataset_config", "vocabulary", "queries", "order_sha256"):
        assert row[0][key] == mlmp[0][key]
    assert config["training_manifest_sha256"] == mlmp[0]["method_config"]["training_manifest_sha256"]
    for episode in row[2]:
        assert episode["diagnostics"] % 2 == 0
        if groups >= 0:
            assert episode["diagnostics"] <= 2 * groups * len(episode["images"])
    lo, hi = interval(row, mlmp)
    return dict(setting=name, group_count=groups, steps=steps, lr=lr, mIoU=row[1]["mIoU"],
                ms=row[1]["ms_per_image"], peak_mib=row[1]["peak_mib"],
                probes=row[1]["diagnostics_per_image"], delta=row[1]["mIoU"] - mlmp[1]["mIoU"], lo=lo, hi=hi)


def pick():
    selection = json.loads((base.RUNS / "selection.json").read_text())
    assert selection["chosen"] == {"trace": PREVIOUS, "mlmp": MLMP}
    mlmp = reference("calibration", MLMP)
    cap = selection["latency_cap"]
    grids = {"two_view": GRID, "confidence": CONFIDENCE}
    observed = {key: [observation("calibration", s, mlmp) for s in cells] for key, cells in grids.items()}
    chosen = {}
    for name, rows in observed.items():
        eligible = [row for row in rows if row["ms"] <= cap]
        assert eligible
        chosen[name] = max(eligible, key=lambda row: (row["mIoU"], -row["ms"]))["setting"]
    receipt = dict(cap=cap, reference=MLMP, observed=observed, chosen=chosen)
    path = RUNS / "selection.json"
    if path.is_file():
        assert json.loads(path.read_text()) == receipt
    else:
        base.evaluate.atomic_json(path, receipt)
    print("Chosen on the training split", chosen, "at", cap, "ms/image", flush=True)
    return receipt


def controls(chosen):
    lookup = {s[0]: s for s in (*GRID, *CONFIDENCE)}
    group = lookup[chosen["two_view"]]
    _, groups, steps, lr = group
    return {
        group[0]: group,
        chosen["confidence"]: lookup[chosen["confidence"]],
        "conf_matched": ("conf_matched", 0, steps, lr),
        "group_four": ("group_four", groups, 4, lr),
        "legacy_matched": ("legacy_matched", -1, steps, lr),
    }


def confidence_sensitivity(receipt):
    """Use the fastest nearly tied no-probe setting on the training cohort."""
    rows = receipt["observed"]["confidence"]
    best = next(row for row in rows if row["setting"] == receipt["chosen"]["confidence"])
    close = [row for row in rows if row["ms"] <= receipt["cap"] and row["mIoU"] >= best["mIoU"] - .05]
    setting = min(close, key=lambda row: row["ms"])["setting"]
    return next(spec for spec in CONFIDENCE if spec[0] == setting)


def timing_delta(tested, reference):
    episodes = list(zip(tested[2][2:], reference[2][2:], strict=True))
    assert all(a["images"] == b["images"] for a, b in episodes)
    diff = np.array([1000 * (a["seconds"] - b["seconds"]) for a, b in episodes])
    sizes = np.array([len(a["images"]) for a, _ in episodes])
    n = len(episodes)
    resamples = np.random.default_rng(2701).multinomial(n, np.full(n, 1 / n), 4000)
    lo, hi = np.quantile((resamples @ diff) / (resamples @ sizes), [.025, .975])
    return dict(delta_ms_vs_grouped=diff.sum() / sizes.sum(), lo_ms_vs_grouped=lo, hi_ms_vs_grouped=hi)


def report():
    receipt = pick()
    selected = receipt["chosen"]
    mlmp = reference("validation", MLMP)
    previous = reference("validation", PREVIOUS)
    variants = controls(selected)
    sensitivity = confidence_sensitivity(receipt)
    if result_path("validation", sensitivity[0]).is_file():
        variants[sensitivity[0]] = sensitivity
    grouped = load_cell(result_path("validation", selected["two_view"]))
    picked_counts = [e["selected_candidates"] for e in grouped[2]]
    rows = [observation("validation", setting, mlmp) for setting in variants.values()]
    for row in rows:
        tested = load_cell(result_path("validation", row["setting"]))
        assert [e["selected_candidates"] for e in tested[2]] == picked_counts
        row["delta_vs_grouped"] = row["mIoU"] - grouped[1]["mIoU"]
        row["lo_vs_grouped"], row["hi_vs_grouped"] = interval(tested, grouped)
        row.update(timing_delta(tested, grouped))
    for name, cell in ((MLMP, mlmp), (PREVIOUS, previous)):
        score = cell[1]["mIoU"]
        config = cell[0]["method_config"]
        lo, hi = interval(cell, mlmp)
        lo_group, hi_group = interval(cell, grouped)
        rows.append(dict(setting=name, group_count=None, steps=config["steps"], lr=config["lr"],
                         mIoU=score, ms=cell[1]["ms_per_image"], peak_mib=cell[1]["peak_mib"],
                         probes=cell[1]["diagnostics_per_image"], delta=score - mlmp[1]["mIoU"], lo=lo, hi=hi,
                         delta_vs_grouped=score - grouped[1]["mIoU"], lo_vs_grouped=lo_group, hi_vs_grouped=hi_group,
                         **timing_delta(cell, grouped)))
    for filename, data in (("group_budget_validation.csv", rows),
                           ("group_budget_calibration.csv", [dict(item, family=key)
                                                             for key, trials in receipt["observed"].items()
                                                             for item in trials])):
        with (OUT / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for row in rows:
        print(row)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("grid", "run", "select", "validation-grid", "sensitivity", "report"))
    p.add_argument("phase", nargs="?", choices=("calibration", "validation"))
    p.add_argument("name", nargs="?")
    args = p.parse_args()
    if args.command == "grid":
        for pair in zip(GRID, CONFIDENCE, strict=True):
            for cell in pair:
                print(cell[0])
    elif args.command == "select":
        pick()
    elif args.command == "validation-grid":
        selection = json.loads((RUNS / "selection.json").read_text())["chosen"]
        for name in controls(selection):
            print(name)
    elif args.command == "sensitivity":
        receipt = json.loads((RUNS / "selection.json").read_text())
        print(confidence_sensitivity(receipt)[0])
    elif args.command == "report":
        report()
    else:
        if args.phase == "calibration":
            choices = {s[0]: s for s in (*GRID, *CONFIDENCE)}
        else:
            receipt = json.loads((RUNS / "selection.json").read_text())
            choices = controls(receipt["chosen"])
            sensitivity = confidence_sensitivity(receipt)
            choices[sensitivity[0]] = sensitivity
        run(args.phase, choices[args.name])


if __name__ == "__main__":
    main()
