"""Compare fixed class normalization to both previous timed COCO Object arms."""

from pathlib import Path
import csv
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "quality_only_supplement"))
from analyze import interval, load_cell

LATENCY = ROOT / "latency_study"


def locked(name, key, arm):
    row = json.loads((LATENCY / name).read_text())[key]
    return load_cell(LATENCY / row["run"].replace("pilot_", "holdout_", 1) / arm / "result.json")


def main():
    equal = load_cell(ROOT / "budget_equal_class_study/equal_class_object/quality/result.json")
    quality = locked("pilot_selection.json", "chosen", "quality")
    mlmp = locked("mlmp_pilot_selection.json", "choice", "mlmp")
    config = equal[0]["method_config"]
    assert equal[1]["images"] == 4496 and config["pilot_excluded"]
    assert config["implementation"] == "packed" and config["assignment"] == "shared"
    assert config["allocation_factor"] == "equal_class"
    for key in ("lr", "steps", "trace_max_regions", "trace_view_batch_size", "vision_outputs",
                "cls_entropy_weight", "trace_reliability_mode", "implementation"):
        assert config[key] == quality[0]["method_config"][key]
    assert config["assignment"] == quality[0]["method_config"]["diagnostic_assignment"]
    for record in (quality, mlmp):
        for key in ("order_sha256", "dataset_config", "queries", "vocabulary"):
            assert equal[0][key] == record[0][key]
    rows = []
    for name, reference in (("packed_quality", quality), ("calibrated_mlmp", mlmp)):
        lo, hi = interval(equal, reference)
        rows.append(dict(reference=name, images=equal[1]["images"],
                         equal_mIoU=equal[1]["mIoU"], reference_mIoU=reference[1]["mIoU"],
                         delta=equal[1]["mIoU"] - reference[1]["mIoU"], lo=lo, hi=hi,
                         equal_ms=equal[1]["ms_per_image"], reference_ms=reference[1]["ms_per_image"],
                         equal_peak_mib=equal[1]["peak_mib"], reference_peak_mib=reference[1]["peak_mib"]))
    with (ROOT / "budget_equal_class.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Timed class normalization verified on 4496 already evaluated images.")


if __name__ == "__main__":
    main()
