"""Check the fixed mean-class rule on both Waterbirds-Seg episode sizes."""

from pathlib import Path
import csv
import sys

OUT = Path(__file__).resolve().parent
REFERENCE = OUT.parent / "quality_only_supplement"
sys.path.insert(0, str(REFERENCE))
from analyze import interval, load_cell


def base_parameters(config):
    return {key: value for key, value in config.items()
            if key not in {"allocation_factor", "factor_cohort", "block_seed"}}


def worst(result):
    assert len(result["groups"]) == 4
    return min(group["fg_IoU"] for group in result["groups"].values())


def main():
    rows = []
    for batch in (2, 16):
        suffix = "_b16" if batch == 16 else ""
        result = load_cell(OUT / "weight_factor_study" / f"wb_sorted{suffix}_mean_class/quality/result.json")
        protocol = result[0]
        assert protocol["episode_seed"] is None and protocol["dataset_config"]["batch_size"] == batch
        assert result[1]["images"] == 2568 and protocol["method_config"]["allocation_factor"] == "mean_class"
        for arm in ("quality", "mlmp"):
            reference = load_cell(REFERENCE / f"heldout_wb{suffix}" / arm / "result.json")
            for key in ("dataset", "order_sha256", "dataset_config", "queries", "vocabulary"):
                assert reference[0][key] == protocol[key]
            if arm == "quality":
                assert base_parameters(protocol["method_config"]) == reference[0]["method_config"]
            low, high = interval(result, reference)
            rows.append(dict(batch=batch, reference=arm, images=2568, mean_mIoU=result[1]["mIoU"],
                             reference_mIoU=reference[1]["mIoU"],
                             delta=result[1]["mIoU"] - reference[1]["mIoU"], lo=low, hi=high,
                             mean_worst_fg_iou=worst(result[1]), reference_worst_fg_iou=worst(reference[1])))
    with (OUT / "waterbirds_mean.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Verified matched Waterbirds-Seg comparisons at batch sizes 2 and 16.")


if __name__ == "__main__":
    main()
