"""Build LaTeX rows for the new, independently checked reviewer contrasts."""
from pathlib import Path
import csv
import json

from make_tables import fmt, signed, tab

OUT=Path(__file__).resolve().parent


def read(name):
    return list(csv.DictReader((OUT/name).open()))


def location():
    rows=[r for r in read("context_location_study.csv") if r["a"]=="near" and r["b"]=="far"]
    assert {r["dataset"] for r in rows}=={"coco_cd","coco_object"}
    names={"coco_cd":"COCO-CD","coco_object":"COCO Object"}
    tab("table_location.tex",[
        (names[r["dataset"]],r["n_images"],fmt(r["mIoU_a"]),fmt(r["mIoU_b"]),
         f"{signed(r['delta'])} [{signed(r['ci95_lower'])}, {signed(r['ci95_upper'])}]") for r in rows])


def objective():
    rows=[r for r in read("objective_factorial.csv") if r["contrast"]=="interaction"]
    assert {r["dataset"] for r in rows}=={"coco_cd","coco_object"}
    names={"coco_cd":"COCO-CD","coco_object":"COCO Object"}
    tab("table_objective.tex",[
        (names[r["dataset"]],r["images"],*(fmt(r[k]) for k in (
            "dense_cls0","dense_cls1","region_cls0","region_cls1")),
         f"{signed(r['delta'])} [{signed(r['lo'])}, {signed(r['hi'])}]")
        for r in rows])


def transfer():
    results=read("ade20k_transfer.csv")
    assert len(results)==4
    method={"confidence":"Initial confidence","mlmp":"MLMP","uniform":"Uniform regions"}
    tab("table_transfer.tex",[
        (r["backbone"],method[r["comparison"]],fmt(r["baseline"]),fmt(r["quality"]),
         f"{signed(r['delta'])} [{signed(r['lo'])}, {signed(r['hi'])}]") for r in results])


def sharing():
    data=read("efficient_study.csv")
    assert len(data)==4 and all(k in data[-1] and data[-1][k] for k in ("mlmp_ms","mlmp_mIoU"))
    names={"object_k8":"Object pilot, $K=8$","object_k16":"Object pilot, $K=16$",
           "cd":"COCO-CD, $K=4$","object_holdout":"Object held-out, $K=8$"}
    tab("table_sharing.tex",[
        (names[r["suite"]],r["images"],fmt(r["exact_mIoU"]),fmt(r["shared_mIoU"]),
         f"{float(r['exact_ms']):.1f}",f"{float(r['shared_ms']):.1f}",
         f"{signed(r['delta'])} [{signed(r['lo'])}, {signed(r['hi'])}]")
        for r in data])


def latency():
    rows = read("latency_study.csv")
    assert sum(row["phase"] == "pilot" for row in rows) == 9
    calibrated = json.loads((OUT/"latency_study/mlmp_pilot_selection.json").read_text())["choice"]
    holdout = read("latency_tuned_mlmp.csv")[1]
    assert calibrated["run"] != "pilot_mlmp" and holdout["run"] == calibrated["run"].replace(
        "pilot_", "holdout_", 1)
    labels = {
        "baseline": "MLMP",
        "exact": "Packed separate views",
        "shared": "Packed shared views",
    }
    for phase in ("pilot", "holdout"):
        table = []
        cohort = [row for row in rows if row["phase"] == phase]
        cohort.insert(1, calibrated if phase == "pilot" else holdout)
        for row in cohort:
            label = labels[row["assignment"]]
            if row["assignment"] == "shared" and row["implementation"] == "reference":
                label = "Original shared views"
            difference = "--"
            if row["run"] not in {"pilot_mlmp", "holdout_mlmp"}:
                difference = f"{signed(row['delta_vs_mlmp'])} [{signed(row['lo'])}, {signed(row['hi'])}]"
            if row["assignment"] == "baseline" and difference != "--":
                label = "Calibrated MLMP"
            table.append((
                label, row["k"] or "--", row["steps"], fmt(row["mIoU"]), difference,
                f"{float(row['ms']):.1f}", f"{float(row['p95_episode_ms_per_image']):.1f}",
                f"{float(row['peak_mib']):.0f}",
            ))
        assert table
        tab(f"table_latency_{phase}.tex", table)


def composition():
    rows = read("composition_study.csv")
    contrasts = read("composition_contrasts.csv")
    scores = {(r["composition"], r["method"]): fmt(r["mIoU"]) for r in rows}
    modes = {
        "homogeneous": ("4", "One", "One"),
        "mixed_class": ("4", "Both", "One"),
        "mixed_scene": ("4", "One", "Both"),
        "mixed_both": ("4", "Both", "Both"),
        "large_mixed": ("16", "Both", "Both"),
    }
    table = []
    for name, (batch, classes, scenes) in modes.items():
        r = next(r for r in contrasts if r["contrast"] == name and r["method"] == "quality_vs_mlmp")
        table.append((batch, classes, scenes, scores[name, "frozen"], scores[name, "quality"], scores[name, "mlmp"],
                      f"{signed(r['delta'])} [{signed(r['lo'])}, {signed(r['hi'])}]"))
    tab("table_composition.tex", table)


def oracle():
    rows = read("oracle_study.csv")
    comparisons = read("oracle_contrasts.csv")
    table = []
    for name, label in (("coco_cd", "COCO-CD"), ("coco_object", "COCO Object")):
        methods = {r["method"]: r for r in rows if r["dataset"] == name}
        reference = methods["oracle"]
        contrast = next(row for row in comparisons if row["dataset"] == name and
                        row["method_a"] == "oracle" and row["method_b"] == "quality")
        table.append((label, reference["images"],
                      *(fmt(methods[method]["mIoU"]) for method in ("uniform", "confidence", "quality", "oracle")),
                      f"{signed(contrast['delta'])} [{signed(contrast['lo'])}, {signed(contrast['hi'])}]"))
    tab("table_oracle.tex", table)


def ade_context():
    rows = read("ade20k_context.csv")
    assert len(rows) == 9
    methods = {"confidence": "Initial confidence", "uniform": "Uniform regions", "mlmp": "MLMP"}
    groups = ("typical", "atypical", "atypical_minus_typical")
    by_key = {(row["comparison"], row["group"]): row for row in rows}
    table = []
    for method, label in methods.items():
        values = [by_key[method, group] for group in groups]
        table.append((label, *(f"{signed(r['delta'])} [{signed(r['lo'])}, {signed(r['hi'])}]"
                               for r in values)))
    tab("table_ade_context.tex", table)


def weight_factor():
    scores = {(row["cohort"], row["method"]): row for row in read("weight_factor_study.csv")}
    contrasts = {(row["cohort"], row["contrast"]): row for row in read("weight_factor_contrasts.csv")}
    bases, effects = [], []
    for cohort, label in (("mixed_both", "COCO-CD, $B=4$"), ("large_mixed", "COCO-CD, $B=16$"),
                          ("ade20k_fixed", "ADE20K, $B=4$")):
        variants = ("confidence", "class_only", "within_only", "quality", "equal_class", "mean_class")
        bases.append((label, *(fmt(scores[cohort, mode]["mIoU"]) if (cohort, mode) in scores else "--"
                               for mode in variants)))
        intervals = []
        for name in ("class_main", "within_main", "interaction"):
            row = contrasts[cohort, name]
            intervals.append(f"{signed(row['delta'])} [{signed(row['lo'])}, {signed(row['hi'])}]")
        effects.append((label, *intervals))
    tab("table_weight_factor.tex", bases)
    tab("table_weight_factor_effects.tex", effects)


def gradient_audit():
    rows = read("gradient_audit_study.csv")
    scores = {(row["dataset"], row["measure"]): row for row in rows}
    table = []
    for dataset, label in (("coco_cd", "COCO-CD"), ("coco_object", "COCO Object"), ("ade20k", "ADE20K")):
        raw = scores[dataset, "rank_confidence"]
        quality = scores[dataset, "rank_q"]
        intervals = []
        for name in ("unlabeled_rank_increment", "partial_rank_increment", "weighted_q_minus_confidence"):
            row = scores[dataset, name]
            intervals.append(f"{float(row['estimate']):+.3f} "
                             f"[{float(row['lo']):+.3f}, {float(row['hi']):+.3f}]")
        table.append((label, f"{float(raw['estimate']):+.3f}",
                      f"{float(quality['estimate']):+.3f}", *intervals))
    tab("table_gradient_audit.tex", table)


def equal_class_confirmation():
    rows = read("equal_class_confirmation.csv")
    names = {"cd_sorted": "COCO-CD, sorted", "cd_shuffled": "COCO-CD, shuffled",
             "wb_sorted": "Waterbirds-Seg, sorted"}
    table = []
    wb_source = OUT / "waterbirds_mean.csv"
    wb = {}
    if wb_source.is_file():
        wb = {(r["batch"], r["reference"]): r for r in read("waterbirds_mean.csv")}
    for row in rows:
        bounds = []
        for reference in ("q", "mlmp"):
            bounds.append(f"{signed(row[f'delta_{reference}'])} "
                          f"[{signed(row[f'lo_{reference}'])}, {signed(row[f'hi_{reference}'])}]")
        mean = row["mean"] or (wb.get(("2", "quality"), {}).get("mean_mIoU") if row["cohort"] == "wb_sorted"
                               else None)
        table.append((names[row["cohort"]], row["batch"], *(fmt(row[k]) for k in ("quality", "mlmp", "equal")),
                      fmt(mean) if mean is not None else "--", *bounds))
    if wb:
        quality, mlmp = (wb["16", model] for model in ("quality", "mlmp"))
        table.append((names["wb_sorted"], "16", fmt(quality["reference_mIoU"]), fmt(mlmp["reference_mIoU"]),
                      "--", fmt(quality["mean_mIoU"]), "--", "--"))
    tab("table_equal_class_confirmation.tex", table)


def training_budget():
    specs = read("train_budget_validation.csv")
    assert all(row["images"] == "5000" for row in specs)
    table = []
    for index, row in enumerate(specs):
        mlmp = row["setting"].startswith("mlmp")
        label = ("MLMP" if mlmp else "Packed TRACE") + (", selected" if index < 2 else ", reference")
        allocation = "Mean class" if row["allocation"] == "mean_class" else ("Pooled" if not mlmp else "--")
        delta = "--" if index == 0 else f"{signed(row['delta'])} [{signed(row['lo'])}, {signed(row['hi'])}]"
        table.append((label, row["region_cap"] or "--", row["steps"], f"{float(row['lr']):.4g}",
                      allocation, fmt(row["mIoU"]), f"{float(row['ms']):.2f}", delta))
    tab("table_train_budget.tex", table)


def group_budget():
    selection = json.loads((OUT / "group_budget_study/selection.json").read_text())["chosen"]
    labels = {
        "mlmp_s10_r4": "Calibrated MLMP",
        "trace_k12_s4_r6": "Previous sharing, 4 updates",
        selection["two_view"]: "Fixed groups, selected",
        "group_four": "Fixed groups, 4 updates",
        "legacy_matched": "Previous sharing, matched updates",
        "conf_matched": "Confidence, matched updates",
        selection["confidence"]: "Confidence, selected",
        "conf_s10_r9": "Confidence, faster calibration point",
    }
    scores = {r["setting"]: r for r in read("group_budget_validation.csv")}
    assert scores.keys() == labels.keys()
    tab("table_group_budget.tex", [
        (label, scores[k]["steps"], f"{float(scores[k]['lr']):.4g}", fmt(scores[k]["probes"]),
         fmt(scores[k]["mIoU"]), fmt(scores[k]["ms"]),
         "--" if k == "mlmp_s10_r4" else (
             f"{signed(scores[k]['delta'])} [{signed(scores[k]['lo'])}, {signed(scores[k]['hi'])}]"))
        for k, label in labels.items()
    ])

    audit_record = json.loads((OUT / "group_budget_audit.json").read_text())
    assert audit_record["protocol"]["images"] == 560 and len(audit_record["episodes"]) == 40
    audit = audit_record["summary"]
    order = {"separate": "Separate probes", "legacy": "Previous sharing", "one": "One group",
             "two": "Two groups", "three": "Three groups", "confidence": "Initial confidence"}
    tab("table_group_audit.tex", [
        (label, fmt(audit[k]["probes_per_image"]["mean"]),
         fmt(audit[k]["extra_protected_fraction"]["mean"] * 100) if k != "confidence" else "--",
         f"{audit[k]['rank_rho']['mean']:.3f}", f"{audit[k]['weight_l1']['mean']:.3f}")
        for k, label in order.items()
    ])

    labels = {"separate": "Separate probes", "legacy": "Previous sharing", "grouped": "Fixed groups",
              "confidence": "Initial confidence"}
    transfer = read("group_budget_transfer.csv")
    assert all(r["steps"] == "5" and r["images"] == "500" and float(r["lr"]) == .0086 for r in transfer)
    tab("table_group_transfer.tex", [
        (labels[r["mode"]], fmt(r["probes"]), fmt(r["mIoU"]), fmt(r["ms"]),
         "--" if r["mode"] == "separate" else f"{signed(r['delta'])} [{signed(r['lo'])}, {signed(r['hi'])}]")
        for r in transfer
    ])


def context_energy():
    scores = {(r["dataset"], r["match"]): r for r in read("context_energy_study.csv")}
    table = []
    for dataset, label in (("coco_cd", "COCO-CD"), ("coco_object", "COCO Object")):
        intervals = []
        for condition in ("area", "area_rgb_rms", "change_with_rms"):
            row = scores[dataset, condition]
            intervals.append(f"{signed(row['delta'])} [{signed(row['lo'])}, {signed(row['hi'])}]")
        table.append((label, scores[dataset, "area"]["images"], *intervals))
    tab("table_context_energy.tex", table)


def tight_budget():
    selection = json.loads((OUT / "tight_budget_study/selection.json").read_text())
    chosen = selection["chosen"]
    configs = chosen | {"coverage": selection["coverage_choice"]}
    labels = {
        chosen["mlmp"]: "MLMP, selected",
        chosen["confidence"]: "Confidence, selected",
        "trace_g2_s4_r9": "TRACE, 12-candidate reference",
        "trace_k24_clean": "Probe 24, confidence shortlist",
        "trace_k24_quality": "Probe 24, two-view shortlist",
        "trace_k24_quality_conf": "Two-view shortlist, confidence weights",
        "trace_k24_all": "Probe and fit 24",
        "trace_k24_area": "Probe 24, area shortlist",
        "conf_k24_matched": "Fit 24, confidence weights",
        "conf_k24_area_matched": "Area shortlist, confidence weights",
    }
    labels[chosen["trace"]] = labels.get(chosen["trace"], "TRACE") + " (selected)"
    rows = read("tight_budget_validation.csv")
    assert all(r["images"] == "5000" for r in rows)
    assert set(configs.values()) | {"conf_k24_area_matched"} <= {r["setting"] for r in rows}
    tab("table_tight_budget.tex", [
        (labels[r["setting"]], r["steps"], f"{float(r['lr']):.4g}", r["groups"] or "--", r["regions"] or "--",
         fmt(r["mIoU"]), fmt(r["ms"]),
         fmt(float(r["fitted_token_fraction"]) * 100) if r["fitted_token_fraction"] else "--")
        for r in rows
    ])

    panels = [
        ("COCO Object", "tight_budget_contrasts.csv", "trace_g2_s4_r9", "trace_k24_"),
        ("COCO-CD", "coverage_transfer_coco_cd_contrasts.csv", "reference", ""),
        ("ADE20K", "coverage_transfer_ade20k_contrasts.csv", "reference", ""),
    ]
    comparisons = []
    for dataset, filename, ref, prefix in panels:
        results = {(r["left"], r["right"]): r for r in read(filename)}
        pairs = [(prefix + "clean", ref), (prefix + "quality", prefix + "clean"),
                 (prefix + "quality", prefix + "quality_conf"), (prefix + "all", prefix + "clean"),
                 (prefix + "area", prefix + "clean")]
        comparisons.append((dataset, *(f"{signed(results[p]['delta'])} "
                                       f"[{signed(results[p]['lo'])}, {signed(results[p]['hi'])}]" for p in pairs)))
    tab("table_coverage_controls.tex", comparisons)


def class_mass_coverage():
    def endpoint(value):
        number = float(value)
        return f"{number:+.4f}" if 0 < abs(number) < .005 else signed(value)

    profiles, controls = [], []
    names = {"coco_object": "COCO Object", "coco_cd": "COCO-CD", "ade20k": "ADE20K"}
    contrasts = [("all_matched", "all"), ("all_matched", "clean"), ("quota_area_matched", "quota_area"),
                 ("quota_area_matched", "clean"), ("quota_area_matched", "quota_area_confidence")]
    for dataset, title in names.items():
        base = f"class_mass_coverage_{dataset}"
        comparison = {(r["left"], r["right"]): r for r in read(f"{base}_contrasts.csv")}
        profiles_by_mode = {(r["mode"], r["profile"]): r for r in read(f"{base}_profiles.csv")}
        summary = [profiles_by_mode["all", "fitted"], profiles_by_mode["clean", "area"],
                   profiles_by_mode["clean", "reliability"]]
        profiles.append((title, *(f"{float(r['tv']):.3f}" for r in summary),
                         f"{float(profiles_by_mode['clean', 'fitted']['concentration']):.3f}",
                         *(f"{float(r['concentration']):.3f}" for r in summary)))
        controls.append((title, *(f"{signed(comparison[p]['delta'])} "
                                   f"[{endpoint(comparison[p]['lo'])}, {endpoint(comparison[p]['hi'])}]"
                                   for p in contrasts)))
    tab("table_class_mass_profiles.tex", profiles)
    tab("table_class_mass_controls.tex", controls)


def waterbirds_score():
    scores = read("waterbirds_score_controls.csv")
    assert [r["batch"] for r in scores] == ["2", "16"]
    tab("table_waterbirds_score.tex", [
        (r["batch"], fmt(r["quality"]), fmt(r["confidence"]), fmt(r["mlmp"]),
         f"{signed(r['delta'])} [{signed(r['lo'])}, {signed(r['hi'])}]") for r in scores])
    factors = {r["arm"]: fmt(r["mIoU"]) for r in read("waterbirds_score_factorial.csv")}
    tab("table_waterbirds_score_factorial.tex", [
        ("Initial confidence", factors["confidence"], factors["within_only"]),
        ("Two-view score", factors["class_only"], factors["quality"]),
    ])


def backbone_score():
    chosen = json.loads((OUT / "backbone_score_study/selection.json").read_text())["chosen"]
    worst = json.loads((OUT / "backbone_score_study/worst_selection.json").read_text())
    observed = {(r["arm"], r["name"]): r for r in read("backbone_score_waterbirds.csv")}
    shown = {("frozen", "s4_r3"): "Frozen"}
    methods = (("quality", "Two-view", "s4_r3"), ("confidence", "Confidence", "s4_r3"),
               ("mlmp", "MLMP", "s10_r1"))
    for arm, label, anchor in methods:
        if chosen[arm] != anchor:
            shown[arm, anchor] = label + ", original schedule"
        shown[arm, chosen[arm]] = label + ", mIoU selection"
        if worst[arm] != chosen[arm]:
            shown[arm, worst[arm]] = label + ", worst-group selection"
    tab("table_backbone_score_waterbirds.tex", [
        (label, observed[key]["steps"], observed[key]["lr"] or "--", fmt(observed[key]["mIoU"]),
         fmt(observed[key]["worst"]), fmt(observed[key]["ms"])) for key, label in shown.items()
    ])

    waterbirds = {r["contrast"]: r for r in read("backbone_score_waterbirds_contrasts.csv")}
    external = {(r["dataset"], r["contrast"]): r for r in read("backbone_score_external_contrasts.csv")}

    def interval_text(r):
        return f"{signed(r['delta'])} [{signed(r['lo'])}, {signed(r['hi'])}]"

    contrasts = [
        ("Waterbirds-Seg", waterbirds["matched_quality_schedule"], waterbirds["within_fixed_quality_totals"],
         waterbirds["selected_mlmp"]),
        *((title, external[dataset, "matched"], external[dataset, "within_fixed_quality_totals"],
           external[dataset, "mlmp"]) for dataset, title in (("coco_cd", "COCO-CD"), ("ade20k", "ADE20K"))),
    ]
    tab("table_backbone_score_contrasts.tex", [(title, *(interval_text(r) for r in rows)) for title, *rows in contrasts])


def selective_probes():
    cells = {(r["dataset"], r["mode"]): r for r in read("selective_probe_validation.csv")}
    labels = {"sparse": "One pair, selective regions",
              "union": "One pair, all regions",
              "confidence": "Initial confidence",
              "two_groups": "Two pairs, all fitted regions",
              "sparse_anchor": "Selective regions, earlier rate",
              "confidence_anchor": "Confidence, earlier rate",
              "previous_trace": "Two pairs, larger probe pool",
              "refresh_sparse": "Selective regions, refreshed",
              "refresh_union": "All regions, refreshed",
              "mlmp_equal_time": "MLMP, one-pair time cap",
              "mlmp": "MLMP, budget-selected"}
    for dataset, title in (("coco_object", "COCO Object"), ("coco_cd", "COCO-CD")):
        modes = ("confidence", "sparse", "union", "two_groups", "mlmp")
        if dataset == "coco_object":
            modes += ("mlmp_equal_time", "previous_trace")
            if (dataset, "sparse_anchor") in cells:
                modes += ("confidence_anchor", "sparse_anchor")
        else:
            modes += ("refresh_sparse", "refresh_union")
        rows = [cells[dataset, mode] for mode in modes]
        tab(f"table_selective_{dataset}.tex", [
            (title if i == 0 else "", labels[r["mode"]], r["steps"], r["lr"],
             fmt(r["views"]), fmt(r["mIoU"]), fmt(r["ms"]))
            for i, r in enumerate(rows)
        ])


if __name__=="__main__":
    import sys
    for stage in sys.argv[1:]:
        {"location":location,"objective":objective,"transfer":transfer,"sharing":sharing,
         "latency":latency,"composition":composition,"oracle":oracle,
         "ade_context":ade_context,"weight_factor":weight_factor,"gradient_audit":gradient_audit,
         "equal_class_confirmation":equal_class_confirmation,"training_budget":training_budget,
         "group_budget":group_budget,"context_energy":context_energy,"tight_budget":tight_budget,
         "class_mass_coverage":class_mass_coverage,"waterbirds_score":waterbirds_score,
         "backbone_score":backbone_score,"selective_probes":selective_probes}[stage]()
