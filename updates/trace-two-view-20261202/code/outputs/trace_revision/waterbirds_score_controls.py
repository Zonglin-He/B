"""Compare native two-view and confidence weights on both Waterbirds episode sizes."""

from argparse import ArgumentParser
from pathlib import Path
import hashlib
import sys

import numpy as np

import tight_budget as tight
from analyze import DRAWS, group_contrasts, interval, load_cell
from summarize import mean_iou
from weight_factor import FactorTRACE

OUT = Path(__file__).resolve().parent
RUNS = OUT / "waterbirds_score_study"
ORIGINAL = OUT.parent / "quality_only_supplement"
EVALUATE = tight.base.evaluate
ARMS = ("quality", "confidence")
FACTORS = ("class_only", "within_only")
BATCHES = (2, 16)


def details(model):
    sha = hashlib.sha256()
    for item in model.last_candidate_stats:
        sha.update(repr(tight.region_id(item)).encode())
        sha.update(item["region"].tobytes())
    return dict(candidate_sha256=sha.hexdigest())


def run(batch, arm):
    if arm in FACTORS:
        assert batch == 16
        build = EVALUATE.build_model
        EVALUATE.ControlledTRACE = FactorTRACE

        def build_factor(args, cfg, classes, roles):
            model, params = build(args, cfg, classes, roles)
            assert not cfg["class_extensions"]
            model.factor = arm
            model.factor_mapping = tuple(range(len(classes)))
            return model, dict(params, allocation_factor=arm)

        EVALUATE.build_model = build_factor
        sys.argv[:] = [sys.argv[0], f"batch_{batch}_{arm}", "waterbirds_seg", "quality", "--batch-size", str(batch)]
    else:
        sys.argv[:] = [sys.argv[0], f"batch_{batch}", "waterbirds_seg", arm, "--batch-size", str(batch)]
    EVALUATE.OUT = RUNS
    EVALUATE.run(EVALUATE.parse_args(), episode_details=details)


def original(batch, arm):
    suffix = "_b16" if batch == 16 else ""
    return load_cell(ORIGINAL / f"heldout_wb{suffix}" / arm / "result.json")


def read(batch, arm):
    folder, model_name = (f"batch_{batch}_{arm}", "quality") if arm in FACTORS else (f"batch_{batch}", arm)
    cell = load_cell(RUNS / folder / model_name / "result.json")
    native = original(batch, "quality")
    for field in ("dataset", "order_sha256", "vocabulary", "queries", "dataset_config", "images"):
        assert cell[0][field] == native[0][field]
    method = cell[0]["method_config"].copy()
    assert method.pop("allocation_factor", None) == (arm if arm in FACTORS else None)
    assert method == native[0]["method_config"]
    assert cell[1]["images"] == 2568 and cell[0]["dataset_config"]["batch_size"] == batch
    assert all(e["steps"] == 4 for e in cell[2])
    if arm == "quality":
        np.testing.assert_array_equal(cell[3], native[3])
    return cell


def reblock(small, large):
    offset, totals = 0, []
    for result in large[2]:
        n = len(result["images"]) // 2
        selected = small[2][offset:offset+n]
        assert [path for e in selected for path in e["images"]] == result["images"]
        totals.append(small[3][offset:offset+n].sum(axis=0))
        offset += n
    assert offset == len(small[2])
    return np.asarray(totals)


def report():
    rows, strata, tested = [], [], {}
    for batch in BATCHES:
        q, p = (read(batch, arm) for arm in ARMS)
        tested[batch] = (q, p)
        reference = original(batch, "mlmp")
        for field in ("order_sha256", "vocabulary", "queries", "dataset_config"):
            assert reference[0][field] == q[0][field]
        lo, hi = interval(q, p)
        lo_mlmp, hi_mlmp = interval(q, reference)
        rows.append(dict(batch=batch, images=2568, quality=q[1]["mIoU"], confidence=p[1]["mIoU"],
                         mlmp=reference[1]["mIoU"], delta=q[1]["mIoU"] - p[1]["mIoU"], lo=lo, hi=hi,
                         delta_vs_mlmp=q[1]["mIoU"] - reference[1]["mIoU"], lo_vs_mlmp=lo_mlmp, hi_vs_mlmp=hi_mlmp))
        for target, c in (("confidence", p), ("mlmp", reference)):
            strata.extend(dict(batch=batch, reference=target, **row) for row in group_contrasts(q, c))

    a, b = tested[2], tested[16]
    paired = [reblock(small, large) for small, large in zip(a, b, strict=True)] + [cell[3] for cell in b]
    size = len(paired[0])
    draws = np.random.default_rng(2701).multinomial(size, np.full(size, 1/size), DRAWS)
    scores = [mean_iou((draws @ counts.reshape(size, -1)).reshape(DRAWS, 2, -1)) for counts in paired]
    lo, hi = np.quantile((scores[0] - scores[1]) - (scores[2] - scores[3]), [.025, .975])
    interaction = dict(delta_small_minus_large=rows[0]["delta"] - rows[1]["delta"], lo=lo.item(), hi=hi.item())
    tight.csv_table("waterbirds_score_controls.csv", rows)
    tight.csv_table("waterbirds_score_groups.csv", strata)
    tight.csv_table("waterbirds_score_interaction.csv", [interaction])
    for result in rows + strata + [interaction]:
        print(result, flush=True)


def report_factorial():
    cells = {arm: read(16, arm) for arm in (*ARMS, *FACTORS)}
    q, p = (cells[arm] for arm in ARMS)
    observed = [{"arm": name, "mIoU": cell[1]["mIoU"]} for name, cell in cells.items()]
    pairs = (("quality", "confidence"), ("quality", "class_only"), ("quality", "within_only"),
             ("within_only", "confidence"), ("class_only", "confidence"))
    rows = []
    for a, b in pairs:
        left, right = cells[a], cells[b]
        lo, hi = interval(left, right)
        rows.append(dict(left=a, right=b, delta=left[1]["mIoU"]-right[1]["mIoU"], lo=lo, hi=hi))
    # The shared episode resample estimates the interaction without treating arms as independent.
    n = len(q[2])
    draws = np.random.default_rng(2701).multinomial(n, np.full(n, 1/n), DRAWS)
    scores = {}
    for a, cell in cells.items():
        scores[a] = mean_iou((draws @ cell[3].reshape(n, -1)).reshape(DRAWS, 2, -1))
    lo, hi = np.quantile(scores["quality"] + scores["confidence"] - scores["class_only"] - scores["within_only"],
                         [.025, .975])
    delta = q[1]["mIoU"] + p[1]["mIoU"] - cells["class_only"][1]["mIoU"] - cells["within_only"][1]["mIoU"]
    rows.append(dict(left="interaction", right="", delta=delta, lo=lo.item(), hi=hi.item()))
    tight.csv_table("waterbirds_score_factorial.csv", observed)
    tight.csv_table("waterbirds_score_factorial_contrasts.csv", rows)
    for row in observed + rows:
        print(row, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("run", "report", "report-factorial"))
    parser.add_argument("batch", nargs="?", type=int, choices=BATCHES)
    parser.add_argument("arm", nargs="?", choices=(*ARMS, *FACTORS))
    args = parser.parse_args()
    if args.operation == "run":
        run(args.batch, args.arm)
    elif args.operation == "report":
        report()
    else:
        report_factorial()
