"""Generate manuscript tables from validated experiment outputs."""
from pathlib import Path
import csv
import json

DIR = Path(__file__).resolve().parent
RESULTS = DIR.parent / "quality_only_supplement"
NAMES = {
    "voc20":"VOC20", "voc21":"VOC21", "pc59":"PC59", "pc60":"PC60",
    "coco_object":"COCO Object", "coco_stuff":"COCO-Stuff",
    "coco_cd":"COCO-CD", "waterbirds_seg":"Waterbirds-Seg",
}
END = r" \\"
MAIN_SUITES = {
    "voc20":"fair_voc20","voc21":"mechanism_voc21","pc59":"fair_pc59","pc60":"fair_pc60",
    "coco_object":"mechanism_obj","coco_stuff":"fair_coco_stuff","coco_cd":"matched_cd_b28",
    "waterbirds_seg":"heldout_wb_b16",
}

def fmt(v):
    return f"{float(v):.2f}"

def signed(v):
    return f"{float(v):+.2f}"

def contrast(row):
    return f"{signed(row['delta_quality_minus_arm'])} [{signed(row['ci95_lower'])}, {signed(row['ci95_upper'])}]"

def data_run(suite, arm):
    return json.loads((RESULTS/suite/arm/"result.json").read_text())

def tab(name, rows):
    (DIR/name).write_text("\n".join(" & ".join(str(v) for v in row)+END for row in rows)+"\n")

def main():
    main_results = list(csv.DictReader((RESULTS/"matched_main.csv").open()))
    assert [r["dataset"] for r in main_results] == list(NAMES)
    table = []
    for r in main_results:
        name = r["dataset"]
        suite = MAIN_SUITES[name]
        control = json.loads((RESULTS/suite/"frozen/protocol.json").read_text())
        assert control["order_sha256"] == r["order_sha256"]
        frozen = data_run(suite,"frozen")
        assert frozen["images"] == int(r["images"])
        table.append((NAMES[name], f"{int(r['images']):,}", r["shared_batch_size"],
                      fmt(frozen["mIoU"]), fmt(r["mlmp_mIoU"]), fmt(r["quality_mIoU"]), contrast(r)))
    tab("table_main.tex",table)
    paired = {(r["suite"],r["comparison_arm"]):r
              for r in csv.DictReader((RESULTS/"paired_deltas.csv").open())}
    mechanism = ("mechanism_obj","mechanism_cd","mechanism_voc21")
    tab("table_mechanism.tex", [
        (name, *(contrast(paired[suite,arm]) if (suite,arm) in paired else "--" for suite in mechanism))
        for name, arm in (
            ("Uniform connected regions","uniform"), ("Original class confidence","confidence"),
            ("Weakened surroundings only","target"), ("Perturbed surroundings only","context"),
            ("Region-PLPD + entropy weighting","plpd_exp"), ("Equal-area shifted mask","sham"),
            ("Historical three-view TRACE","three"),
        )
    ])
    tab("table_batch.tex", [(NAMES[data],batch,order,fmt(data_run(suite,"quality")["mIoU"]),
                            fmt(data_run(suite,"mlmp")["mIoU"]),contrast(paired[suite,"mlmp"]))
                           for data,batch,order,suite in (
                               ("coco_cd",4,"Sorted","matched_cd"),
                               ("coco_cd",16,"Sorted","matched_cd_b16"),
                               ("coco_cd",28,"Sorted","matched_cd_b28"),
                               ("coco_cd",28,"Shuffled","matched_cd_shuffle28"),
                               ("waterbirds_seg",2,"Sorted","heldout_wb"),
                               ("waterbirds_seg",16,"Sorted","heldout_wb_b16"),
                           )])
    tab("table_cost.tex", [(label,fmt(d["mIoU"]),f"{d['ms_per_image']:.1f}",
                            f"{d['peak_mib']:,.0f}",f"{d['diagnostics_per_image']:.1f}")
                           for label,suite,arm in (
                               ("MLMP","budget_obj","mlmp"),("Three-view TRACE","budget_obj","three"),
                               ("Two-view TRACE","budget_obj","quality"),
                               ("Two-view TRACE, $K=4$, 4 steps","budget_obj_k4_s4","quality"),
                               ("Two-view TRACE, $K=8$, 5 steps","budget_obj","quality_small_k"),
                           ) for d in (data_run(suite,arm),)])
    tab("table_shift.tex", [(name,*(contrast(paired["stress_"+ds+"_"+condition,"mlmp"])
                                    for ds in ("coco_cd","coco_object")))
                           for condition,name in (("clean","Clean"),("noise-1","Noise, mild"),
                               ("noise-3","Noise, stronger"),("blur-1","Blur, mild"),
                               ("blur-3","Blur, stronger"),("contrast-1","Contrast, mild"),
                               ("contrast-3","Contrast, stronger"))])
    tab("table_backbone.tex", [(NAMES[data],data_run(suite,"quality")["images"],fmt(data_run(suite,"mlmp")["mIoU"]),
                               fmt(data_run(suite,"quality")["mIoU"]),contrast(paired[suite,"mlmp"]))
                              for data in ("voc21","coco_cd") for suite in ("backbone_"+data,)])
    tab("table_groups.tex", [(label,fmt(r["mIoU"]),*(fmt(r["groups"][g]["fg_IoU"]) for g in "0123"),
                             fmt(min(v["fg_IoU"] for v in r["groups"].values())))
                            for label,arm in (("MLMP","mlmp"),("TPT","tpt"),("TRACE","quality"))
                            for r in (data_run("heldout_wb_b16",arm),)])
    tab("table_configs.tex", [(NAMES[data],d["dataset_config"]["batch_size"],
                              d["method_config"]["trace_max_regions"],d["method_config"]["steps"],
                              format(d["method_config"]["lr"],".5g"),d["method_config"]["trace_view_batch_size"])
                             for data,suite in MAIN_SUITES.items()
                             for d in (json.loads((RESULTS/suite/"quality/protocol.json").read_text()),)])


if __name__ == "__main__":
    main()
