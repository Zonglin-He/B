"""Render manuscript inserts from matched existing records and the final class-union cells."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys

from make_tables import tab, fmt, signed, contrast

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / "quality_only_supplement"
sys.path.insert(0, str(SOURCE))
from analyze import interval, load_cell


def read(suite, arm):
    return load_cell(SOURCE / suite / arm / "result.json")


def checked_order(*cells):
    ref = cells[0][0]
    for cell in cells[1:]:
        for field in ("dataset_config", "order_sha256", "queries", "vocabulary", "images", "backbone"):
            assert cell[0][field] == ref[field]
        assert [row["images"] for row in cell[2]] == [row["images"] for row in cells[0][2]]


def csv_file(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tent():
    rows = []
    for suite, batch, order in (("matched_cd", 4, "Fixed"), ("matched_cd_shuffle28", 28, "Shuffled")):
        q, m, t = (read(suite, arm) for arm in ("quality", "mlmp", "tent"))
        checked_order(q, m, t)
        p = q[0]
        assert p["images"] == 500 and p["dataset_config"]["batch_size"] == batch
        assert (p["episode_seed"] is None) == (order == "Fixed")
        assert m[0]["episode_seed"] == t[0]["episode_seed"] == p["episode_seed"]
        lo, hi = interval(q, t)
        rows.append(dict(batch=batch, order=order, images=p["images"], trace=q[1]["mIoU"],
                         tent=t[1]["mIoU"], mlmp=m[1]["mIoU"],
                         delta_trace_tent=q[1]["mIoU"]-t[1]["mIoU"], lo=lo, hi=hi,
                         order_sha256=p["order_sha256"]))
    csv_file("cd_tent_existing.csv", rows)
    tab("table_cd_tent.tex", [
        (r["batch"], r["order"], *(fmt(r[arm]) for arm in ("trace", "tent", "mlmp")),
         f"{signed(r['delta_trace_tent'])} [{signed(r['lo'])}, {signed(r['hi'])}]") for r in rows
    ])


def image_set(cell):
    return {Path(image).name for e in cell[2] for image in e["images"]}


def independent():
    tight = OUT/"tight_budget_study"
    receipt = json.loads((tight/"selection.json").read_text())

    def obj(phase, family):
        setting = receipt["chosen"][family]
        arm = "mlmp" if family == "mlmp" else "quality"
        return load_cell(tight/f"{phase}_{setting}"/arm/"result.json")

    order = ("mlmp", "confidence", "trace")
    obj_test = [read("mechanism_obj", "frozen"), *(obj("validation", arm) for arm in order)]
    obj_dev = [obj("calibration", arm) for arm in order]
    checked_order(*obj_test)
    checked_order(*obj_dev)
    assert obj_dev[0][1]["images"] == 560 and obj_test[0][1]["images"] == 5000
    assert image_set(obj_test[0]).isdisjoint(image_set(obj_dev[0]))
    for family, trial, result in zip(order, obj_dev, obj_test[1:], strict=True):
        assert trial[0]["method_config"]["settings_id"] == result[0]["method_config"]["settings_id"] == receipt["chosen"][family]
        assert trial[1]["ms_per_image"] <= receipt["cap"]

    wb = OUT/"backbone_score_study"
    wb_select = json.loads((wb/"selection.json").read_text())["chosen"]

    def context(phase, arm):
        key = "s4_r3" if arm == "frozen" else wb_select[arm]
        return load_cell(wb/f"{phase}_{arm}_{key}"/arm/"result.json")

    order = ("mlmp", "confidence", "quality")
    wb_test = [context("test", arm) for arm in ("frozen", *order)]
    wb_dev = [context("calibration", arm) for arm in order]
    checked_order(*wb_dev)
    checked_order(*wb_test)
    assert wb_dev[0][1]["images"] == 288 and wb_test[0][1]["images"] == 2568
    assert image_set(wb_test[0]).isdisjoint(image_set(wb_dev[0]))
    for dev, test in zip(wb_dev, wb_test[1:], strict=True):
        for key in ("steps", "lr"):
            assert dev[0]["method_config"][key] == test[0]["method_config"][key]

    rows = []
    for ds, cal, ev in (("COCO Object",obj_dev,obj_test), ("Waterbirds-Seg",wb_dev,wb_test)):
        record = dict(dataset=ds, backbone=ev[0][0]["backbone"], calibration_images=cal[0][1]["images"],
                      evaluation_images=ev[0][1]["images"], evaluation_order_sha256=ev[0][0]["order_sha256"])
        for label, cell in zip(("frozen","mlmp","confidence","trace"),ev,strict=True):
            record[label] = cell[1]["mIoU"]
        rows.append(record)
    csv_file("independent_confirmation.csv", rows)
    tab("table_independent_confirmation.tex", [
        (r["dataset"], r["backbone"], f"{r['calibration_images']:,}", f"{r['evaluation_images']:,}",
         *(fmt(r[k]) for k in ("frozen","mlmp","confidence","trace"))) for r in rows
    ])


def separation():
    with (OUT/"candidate_separation_study/paired.csv").open() as stream:
        records = {r["dataset"]: r for r in csv.DictReader(stream)}
    ordered = [records[ds] for ds in ("coco_object","coco_cd")]
    by_dataset = [dict(r, delta_quality_minus_arm=r["full_minus_union"]) for r in ordered]
    tab("table_candidate_separation_contrasts.tex",
        [("w/o Candidate Separation", *(contrast(r) for r in by_dataset), "--")])
    tab("table_candidate_separation_row.tex",
        [("w/o Candidate Separation", *(fmt(r["class_union_mIoU"]) for r in ordered))])
    by_name = (("coco_object", "COCO Object"), ("coco_cd", "COCO-CD"), ("pc60", "PC60"))
    tab("table_candidate_separation_details.tex", [
        (label, f"{int(row['images']):,}", fmt(row["full_mIoU"]), fmt(row["class_union_mIoU"]),
         fmt(row["full_selected_per_image"]), fmt(row["class_union_selected_per_image"]),
         f"{100*float(row['class_union_token_coverage']):.4f}")
        for key, label in by_name for row in (records[key],)
    ])


def four_way_ablation():
    with (OUT/"candidate_separation_study/pc60_ablation.csv").open() as stream:
        pc60 = list(csv.DictReader(stream))
    with (OUT/"candidate_separation_study/paired.csv").open() as stream:
        unions = {r["dataset"]: float(r["class_union_mIoU"]) for r in csv.DictReader(stream)}
    expected = ("w/o Candidate Separation", "w/o Source Tracing", "w/o Reliability Weighting", "Full TRACE")
    assert tuple(r["variant"] for r in pc60) == expected
    rows = [
        (row["variant"], *(fmt(unions[ds] if arm is None else read(suite, arm)[1]["mIoU"])
                           for ds, suite in (("coco_object", "mechanism_obj"), ("coco_cd", "mechanism_cd"))),
         fmt(row["mIoU"]))
        for row, arm in zip(pc60, (None, "confidence", "uniform", "quality"), strict=True)
    ]
    tab("table_four_ablations.tex", rows)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--existing-only", action="store_true")
    args = p.parse_args()
    tent()
    independent()
    if not args.existing_only:
        separation()
        four_way_ablation()
