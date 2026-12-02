"""Verify class-total normalization under episode orders formed without labels."""

from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parent
SUPPLEMENT = ROOT.parent / "quality_only_supplement"
sys.path.insert(0, str(SUPPLEMENT))
from analyze import interval, load_cell

RUNS = ROOT / "weight_factor_study"


def method_config(protocol):
    return {key: value for key, value in protocol["method_config"].items()
            if key not in {"allocation_factor", "factor_cohort", "block_seed"}}


def main():
    rows = []
    for tag, q_path, mlmp_path, batch, seed in (
        ("cd_sorted", RUNS / "cd_sorted_quality/quality", SUPPLEMENT / "matched_cd/mlmp", 4, None),
        ("cd_shuffled", RUNS / "cd_shuffled_quality/quality", SUPPLEMENT / "equal_class_cd_shuffle4_mlmp/mlmp", 4, 271227),
        ("wb_sorted", SUPPLEMENT / "heldout_wb/quality", SUPPLEMENT / "heldout_wb/mlmp", 2, None),
    ):
        method = load_cell(RUNS / f"{tag}_equal_class/quality/result.json")
        q = load_cell(q_path / "result.json")
        mlmp = load_cell(mlmp_path / "result.json")
        assert method[0]["method_config"]["factor_cohort"] == tag
        assert method[0]["method_config"]["allocation_factor"] == "equal_class"
        assert method_config(method[0]) == method_config(q[0])
        for file in (method, q, mlmp):
            assert file[0]["episode_seed"] == seed and file[0]["dataset_config"]["batch_size"] == batch
            for key in ("dataset", "order_sha256", "dataset_config", "queries", "vocabulary"):
                assert file[0][key] == method[0][key]
        lo_q, hi_q = interval(method, q)
        lo_mlmp, hi_mlmp = interval(method, mlmp)
        scores = [cell[1]["mIoU"] for cell in (method, q, mlmp)]
        confidence_delta = confidence_lo = confidence_hi = None
        mean_score = mean_delta = mean_lo = mean_hi = mean_delta_mlmp = mean_lo_mlmp = mean_hi_mlmp = None
        if tag.startswith("cd_"):
            confidence = load_cell(RUNS / f"{tag}_equal_confidence/quality/result.json")
            assert method_config(confidence[0]) == method_config(q[0])
            assert confidence[0]["method_config"]["allocation_factor"] == "equal_confidence"
            confidence_lo, confidence_hi = interval(method, confidence)
            confidence_delta = scores[0] - confidence[1]["mIoU"]
            mean = load_cell(RUNS / f"{tag}_mean_class/quality/result.json")
            assert method_config(mean[0]) == method_config(q[0])
            assert mean[0]["method_config"]["allocation_factor"] == "mean_class"
            mean_score = mean[1]["mIoU"]
            mean_lo, mean_hi = interval(mean, q)
            mean_lo_mlmp, mean_hi_mlmp = interval(mean, mlmp)
            mean_delta = mean_score - scores[1]
            mean_delta_mlmp = mean_score - scores[2]
        rows.append(dict(dataset=method[0]["dataset"], cohort=tag, images=method[1]["images"],
                         batch=batch, equal=scores[0], quality=scores[1], mlmp=scores[2],
                         delta_q=scores[0] - scores[1], lo_q=lo_q, hi_q=hi_q,
                         delta_mlmp=scores[0] - scores[2], lo_mlmp=lo_mlmp, hi_mlmp=hi_mlmp,
                         delta_equal_confidence=confidence_delta, lo_equal_confidence=confidence_lo,
                         hi_equal_confidence=confidence_hi, mean=mean_score, mean_delta_q=mean_delta,
                         mean_lo_q=mean_lo, mean_hi_q=mean_hi, mean_delta_mlmp=mean_delta_mlmp,
                         mean_lo_mlmp=mean_lo_mlmp, mean_hi_mlmp=mean_hi_mlmp))
    with (ROOT / "equal_class_confirmation.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Verified label-free episode orders on", len(rows), "paired comparisons.")


if __name__ == "__main__":
    main()
