"""Test sparse protected masks while keeping the regional objective's masks fixed."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

import budget_views as packed
import cd_short_mlmp as cd
import coverage_transfer as transfer
import group_budget as groups
import tight_budget as tight
import train_budget as base
from analyze import group_contrasts, interval, load_cell

OUT = Path(__file__).resolve().parent
RUNS = OUT / "selective_probe_study"
GRID = {f"s{steps}_r{int(lr * 1000)}": (steps, lr)
        for steps in (4, 5) for lr in (.006, .009, .014, .020)}
MODES = ("sparse", "union", "confidence", "two_groups")
REFRESH = ("refresh_sparse", "refresh_union")
ANCHOR = "s4_r9"
MLMP_EXTENSION = {"mlmp_s5_r20": .020, "mlmp_s5_r28": .028}


class SelectiveTRACE(groups.FixedGroupsTRACE):
    def collect_trace_candidates(self, *args, **kwargs):
        candidates = super().collect_trace_candidates(*args, **kwargs)
        if not self.area_shortlist:
            return candidates
        by_image = defaultdict(list)
        for row in candidates:
            by_image[row["image_idx"]].append(row)
        return [row for rows in by_image.values()
                for row in sorted(rows, key=lambda r: -r["area"])[:self.area_shortlist]]

    def representatives(self, candidates):
        """Prioritize canonical class coverage, then fill by area."""
        by_patch = defaultdict(list)
        for row in candidates:
            by_patch[row["batch_idx"]].append(row)
        for rows in by_patch.values():
            largest = sorted(rows, key=lambda row: -row["area"])
            labels = set()
            first, rest = [], []
            for row in largest:
                label = self.canonical[row["class_idx"]]
                (rest if label in labels else first).append(row)
                labels.add(label)
            count = max(1, (len(rows) + 2) // 3)
            yield from (first + rest)[:count]

    def evaluate_trace_views(self, images, probabilities, candidates):
        if self.probe_mode != "sparse":
            return super().evaluate_trace_views(images, probabilities, candidates)
        probed = list(self.representatives(candidates))
        scores = super().evaluate_trace_views(images, probabilities, probed)
        by_key = {tight.region_id(row): row for row in scores}
        support = defaultdict(float)
        confidence = defaultdict(float)
        for row in scores:
            label = self.canonical[row["class_idx"]]
            support[label] += row["reliability"]
            confidence[label] += row["confidence"]
        fallback = sum(support.values()) / sum(confidence.values())
        ratios = {label: support[label] / total for label, total in confidence.items()}
        fitted = []
        for row in candidates:
            observed = by_key.get(tight.region_id(row))
            if observed is None:
                ratio = ratios.get(self.canonical[row["class_idx"]], fallback)
                fitted.append(dict(row, reliability=row["confidence"] * ratio))
            else:
                fitted.append(observed)
        return fitted


def options(mode, dataset):
    mode = mode.removeprefix("refresh_")
    return dict(probe_mode=mode, area_shortlist=12 if dataset == "coco_object" else 0,
                group_count={"sparse": 1, "union": 1, "confidence": 0, "two_groups": 2}[mode])


class RefreshTRACE(SelectiveTRACE):
    def adapt(self, images, valid_mask=None, image_ids=None):
        """Refresh scores on the initial masks halfway through the updates."""
        assert not self.cls_entropy_weight and not self.runtime
        self.reset()
        self.last_refresh_drift = None
        terms = self.estimate_trace_reliability(images, valid_mask, image_ids)["region_terms"]
        if not terms:
            return []
        initial = self.last_candidate_stats
        shape = (len(images), *initial[0]["region"].shape)
        weights = packed.packed_weights(initial, shape, images.device)
        losses = []
        for step in range(self.steps):
            if step == self.steps // 2:
                first_views = self.last_probe_views
                refreshed = self.evaluate_trace_views(images, None, initial)
                self.last_probe_views += first_views
                weights = packed.packed_weights(refreshed, shape, images.device)
                q0 = np.array([row["reliability"] for row in initial])
                q1 = np.array([row["reliability"] for row in refreshed])
                self.last_refresh_drift = float(np.abs(q0 / q0.sum() - q1 / q1.sum()).sum() / 2)
                self.last_candidate_stats = refreshed
            logits = torch.nan_to_num(self.forward_adapt_logits(images).float(),
                                      nan=0.0, posinf=1e4, neginf=-1e4)
            entropy = torch.nan_to_num(self.trace_softmax_entropy(logits),
                                       nan=0.0, posinf=0.0, neginf=0.0)
            loss = packed.packed_loss(entropy, weights)
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            losses.append(loss.detach())
        return torch.stack(losses).tolist()


def details(model):
    rows = model.last_candidate_stats
    observed = [row for row in rows if "target_support" in row]
    digest = hashlib.sha256()
    for row in sorted(rows, key=tight.region_id):
        digest.update(repr(tight.region_id(row)).encode())
        digest.update(row["region"].tobytes())
    assert len(observed) <= len(rows)
    return dict(fit_mask_sha256=digest.hexdigest(), directly_probed=len(observed),
                refresh_drift=getattr(model, "last_refresh_drift", None),
                protected_tokens=sum(row["area"] for row in observed),
                fitted_tokens=sum(row["area"] for row in rows))


def path(phase, name, mode):
    if phase == "cd":
        return RUNS / phase / mode / "coco_cd/reference/quality/result.json"
    return RUNS / f"{phase}_{name}_{mode}/quality/result.json"


def run(phase, name, mode):
    if phase == "cd":
        refreshed = mode in REFRESH
        controls = options(mode, "coco_cd")
        if refreshed:
            controls["refresh_after_updates"] = transfer.RECIPES["coco_cd"][3] // 2
        transfer.run("coco_cd", "reference", trace_class=RefreshTRACE if refreshed else SelectiveTRACE,
                     extra=controls, details=details, output=RUNS / phase / mode)
        return
    assert mode in MODES
    steps, lr = GRID[name]
    base.run(phase, (f"{name}_{mode}", steps, lr, 24, "pooled"), output=RUNS,
             trace_class=SelectiveTRACE, trace_options=options(mode, "coco_object"),
             episode_details=details)


def load(phase, spec, mode, reference):
    cell = load_cell(path(phase, spec, mode))
    config = cell[0]["method_config"]
    steps, lr = (5, .0086) if phase == "cd" else GRID[spec]
    assert (config["steps"], config["lr"]) == (steps, lr)
    dataset = "coco_cd" if phase == "cd" else "coco_object"
    assert all(config[field] == value for field, value in options(mode, dataset).items())
    assert reference[1]["images"] == cell[1]["images"] == {"calibration": 560, "validation": 5000, "cd": 500}[phase]
    for name in ("order_sha256", "dataset_config", "vocabulary", "queries"):
        assert cell[0][name] == reference[0][name]
    assert all(e["steps"] == steps for e in cell[2])
    passes = 2 if mode in REFRESH else 1
    assert all(e["diagnostics"] <= 2 * passes * config["group_count"] * len(e["images"]) for e in cell[2])
    if phase != "cd":
        assert config["training_manifest_sha256"] == reference[0]["method_config"]["training_manifest_sha256"]
    return cell


def selection(phase):
    root = cd.RUNS if phase == "cd" else tight.RUNS
    return json.loads((root / "selection.json").read_text())


def object_reference(phase, point):
    return load_cell(tight.result_path(phase, point))


def choose():
    previous = selection("validation")
    mlmp = object_reference("calibration", previous["chosen"]["mlmp"])
    rows = []
    for name, (steps, lr) in GRID.items():
        _, r, _, _ = load("calibration", name, "sparse", mlmp)
        rows.append(dict(setting=name, steps=steps, lr=lr, mIoU=r["mIoU"], ms=r["ms_per_image"]))
    cap = previous["cap"]
    best = max((row for row in rows if row["ms"] <= cap), key=lambda row: (row["mIoU"], -row["ms"]))
    receipt = dict(chosen=best["setting"], cap=cap, trials=rows)
    location = RUNS / "selection.json"
    if location.is_file():
        assert json.loads(location.read_text()) == receipt
    else:
        base.evaluate.atomic_json(location, receipt)
    tight.csv_table("selective_probe_calibration.csv", rows)
    return receipt


def mlmp_path(phase, name):
    return RUNS / f"{phase}_{name}/mlmp/result.json"


def choose_mlmp():
    """Calibrate a second MLMP point at the selected one-pair training time."""
    original = selection("validation")
    baseline = object_reference("calibration", original["chosen"]["mlmp"])
    trials = list(original["evaluated"]["mlmp"])
    for name, lr in MLMP_EXTENSION.items():
        candidate = load_cell(mlmp_path("calibration", name))
        tight.same_split(candidate, baseline)
        protocol, result, _, _ = candidate
        assert result["images"] == 560
        assert (protocol["method_config"]["steps"], protocol["method_config"]["lr"]) == (5, lr)
        trials.append(dict(setting=name, steps=5, lr=lr, mIoU=result["mIoU"],
                           ms=result["ms_per_image"]))
    sparse = choose()
    cap = next(trial["ms"] for trial in sparse["trials"] if trial["setting"] == sparse["chosen"])
    best = max((r for r in trials if r["ms"] <= cap), key=lambda r: (r["mIoU"], -r["ms"]))
    receipt = dict(cap=cap, chosen=best["setting"], steps=best["steps"], lr=best["lr"], trials=trials)
    location = RUNS / "mlmp_equal_time_selection.json"
    if location.is_file():
        assert json.loads(location.read_text()) == receipt
    else:
        base.evaluate.atomic_json(location, receipt)
    return receipt


def report():
    rows = []
    picked = choose()["chosen"]
    previous = selection("validation")["chosen"]
    for dataset, phase in (("coco_object", "validation"), ("coco_cd", "cd")):
        if phase == "validation":
            mlmp = object_reference("validation", previous["mlmp"])
            previous_trace = object_reference("validation", previous["trace"])
            arms = {mode: load(phase, picked, mode, mlmp) for mode in MODES}
            for mode in MODES:
                assert [e["fit_mask_sha256"] for e in arms[mode][2]] == [
                    e["fit_mask_sha256"] for e in previous_trace[2]]
            if picked != ANCHOR:
                arms.update({f"{mode}_anchor": load(phase, ANCHOR, mode, mlmp) for mode in ("sparse", "confidence")})
                for mode in ("sparse_anchor", "confidence_anchor"):
                    assert [e["fit_mask_sha256"] for e in arms[mode][2]] == [
                        e["fit_mask_sha256"] for e in arms["sparse"][2]]
            arms.update(previous_trace=previous_trace)
            fast_selection = RUNS / "mlmp_equal_time_selection.json"
            if fast_selection.is_file():
                fast = json.loads(fast_selection.read_text())
                source = mlmp_path("validation", fast["chosen"])
                if source.is_file():
                    arms["mlmp_equal_time"] = load_cell(source)
                    tight.same_split(arms["mlmp_equal_time"], mlmp)
                    method = arms["mlmp_equal_time"][0]["method_config"]
                    assert (method["steps"], method["lr"]) == (fast["steps"], fast["lr"])
        else:
            reference = load_cell(transfer.result_path(dataset, "reference"))
            modes = (*MODES, *(mode for mode in REFRESH if path(phase, "-", mode).is_file()))
            arms = {mode: load(phase, "-", mode, reference) for mode in modes}
            for mode in arms:
                assert [e["fit_mask_sha256"] for e in arms[mode][2]] == [
                    e["fit_mask_sha256"] for e in reference[2]]
            arms = {mode: cd.subset(cell, cd.TEST) for mode, cell in arms.items()}
            assert arms["two_groups"][1]["mIoU"] == cd.subset(reference, cd.TEST)[1]["mIoU"]
            mlmp = cd.read("evaluation", selection("cd")["chosen"], arms["sparse"])
        for mode, cell in dict(arms, mlmp=mlmp).items():
            config, r, episodes, _ = cell
            lo, hi = interval(cell, mlmp)
            match = arms["confidence_anchor" if mode.endswith("_anchor") else "confidence"]
            conf_lo, conf_hi = interval(cell, match)
            q_lo, q_hi = interval(cell, arms["two_groups"])
            union_lo, union_hi = interval(cell, arms["union"])
            observed = all("directly_probed" in episode for episode in episodes)
            drift = [e["refresh_drift"] for e in episodes if e.get("refresh_drift") is not None]
            frozen = arms[mode.removeprefix("refresh_")] if mode in REFRESH else None
            refresh_lo, refresh_hi = interval(cell, frozen) if frozen else (None, None)
            worst = next((r for r in group_contrasts(cell, mlmp) if r["group"] == "worst"), {})
            latency = {k.replace("grouped", "mlmp"): v for k, v in groups.timing_delta(cell, mlmp).items()}
            rows.append(dict(dataset=dataset, mode=mode, images=r["images"],
                             steps=config["method_config"]["steps"], lr=config["method_config"]["lr"],
                             mIoU=r["mIoU"], ms=r["ms_per_image"], views=r["diagnostics_per_image"],
                             directly_probed_fraction=sum(e["directly_probed"] for e in episodes) /
                             sum(e["selected_candidates"] for e in episodes) if observed else None,
                             protected_token_fraction=sum(e["protected_tokens"] for e in episodes) /
                             sum(e["fitted_tokens"] for e in episodes) if observed else None,
                             delta_mlmp=r["mIoU"] - mlmp[1]["mIoU"], mlmp_lo=lo, mlmp_hi=hi,
                             delta_confidence=r["mIoU"] - match[1]["mIoU"], confidence_lo=conf_lo, confidence_hi=conf_hi,
                             delta_two_groups=r["mIoU"] - arms["two_groups"][1]["mIoU"],
                             two_groups_lo=q_lo, two_groups_hi=q_hi,
                             delta_union=r["mIoU"] - arms["union"][1]["mIoU"],
                             union_lo=union_lo, union_hi=union_hi,
                             delta_frozen=r["mIoU"] - frozen[1]["mIoU"] if frozen else None,
                             frozen_lo=refresh_lo, frozen_hi=refresh_hi,
                             refresh_drift=float(np.mean(drift)) if drift else None,
                             worst_fg_delta_mlmp=worst.get("delta_quality_minus_arm_fg_iou"),
                             worst_fg_lo=worst.get("ci95_lower"),
                             worst_fg_hi=worst.get("ci95_upper"), **latency))
    tight.csv_table("selective_probe_validation.csv", rows)
    for row in rows:
        print(row, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("run", "select", "report", "run-mlmp"))
    p.add_argument("phase", nargs="?", choices=("calibration", "validation", "cd"))
    p.add_argument("name", nargs="?")
    p.add_argument("mode", nargs="?", choices=(*MODES, *REFRESH))
    args = p.parse_args()
    if args.command == "run":
        run(args.phase, args.name, args.mode)
    elif args.command == "run-mlmp":
        if args.phase == "calibration":
            spec = dict(chosen=args.name, steps=5, lr=MLMP_EXTENSION[args.name])
        else:
            spec = choose_mlmp()
        base.run(args.phase, (spec["chosen"], spec["steps"], spec["lr"], None, "none"), output=RUNS)
    elif args.command == "select":
        print(choose()["chosen"])
    else:
        report()
