"""Transfer candidate coverage controls at each dataset's fixed adaptation recipe."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import ade20k_transfer
import budget_views as packed
from analyze import interval, load_cell
from tight_budget import CoverageTRACE, coverage_details, csv_table

OUT = Path(__file__).resolve().parent
RUNS = OUT / "coverage_transfer_study"
RECIPES = {"coco_cd": (500, 28, 4, 5, .0086), "ade20k": (2000, 4, 8, 10, .001)}
MODES = ("reference", "all", "clean", "quality", "quality_conf", "area")


def result_path(dataset, mode):
    return RUNS / dataset / mode / "quality/result.json"


def run(dataset, mode, *, trace_class=CoverageTRACE, extra=None, details=coverage_details, output=RUNS):
    n, batch, k, steps, lr = RECIPES[dataset]
    if dataset == "ade20k":
        ade20k_transfer.configure()
    evaluate = packed.evaluate
    original_setup, original_build = evaluate.setup_data, evaluate.build_model
    pool = k if mode == "reference" else 2 * k
    policy = "all" if mode == "reference" else mode
    sys.argv[:] = [sys.argv[0], mode, dataset, "quality", "--max-regions", str(pool)]
    args = evaluate.parse_args()
    model_inputs = {}

    def setup(*args):
        cfg, ds, vocab, queries, roles, mapping, groups = original_setup(*args)
        assert (len(ds), cfg["batch_size"], cfg["trace_max_regions"], cfg["steps"], cfg["lr"]) == (n, batch, k, steps, lr)
        model_inputs["canonical"] = mapping or tuple(range(len(queries)))
        return cfg, ds, vocab, queries, roles, mapping, groups

    def build(*args):
        model, params = original_build(*args)
        controls = dict(group_count=2, record_candidate_proposals=True, policy=policy, shortlist=k)
        controls.update(extra or {})
        for name, value in controls.items():
            setattr(model, name, value)
        model.class_weighting = "pooled"
        model.canonical = model_inputs["canonical"]
        return model, dict(params, **controls)

    packed.assignment = "shared"
    evaluate.setup_data = setup
    evaluate.build_model = build
    evaluate.ControlledTRACE = trace_class
    evaluate.OUT = output / dataset
    evaluate.run(args, episode_details=details)


def report(dataset):
    n, batch, k, steps, lr = RECIPES[dataset]
    required = MODES if result_path(dataset, "area").is_file() else MODES[:-1]
    data = {mode: load_cell(result_path(dataset, mode)) for mode in required}
    reference = data["reference"]
    pools = {tuple(e["probe_pool_sha256"] for e in data[mode][2]) for mode in required[1:]}
    assert len(pools) == 1
    for left, right in (("reference", "clean"), ("quality", "quality_conf")):
        assert [e["fit_mask_sha256"] for e in data[left][2]] == [e["fit_mask_sha256"] for e in data[right][2]]

    rows = []
    for mode, cell in data.items():
        protocol, r, episodes, _ = cell
        config = protocol["method_config"]
        assert r["images"] == n and protocol["dataset_config"]["batch_size"] == batch
        assert (config["steps"], config["lr"], config["group_count"]) == (steps, lr, 2)
        assert config["trace_max_regions"] == (k if mode == "reference" else 2 * k)
        for field in ("order_sha256", "vocabulary", "queries", "dataset_config"):
            assert protocol[field] == reference[0][field]
        assert all(e["diagnostics"] <= 4 * len(e["images"]) for e in episodes)
        lo, hi = interval(cell, reference)
        rows.append(dict(mode=mode, images=n, mIoU=r["mIoU"], ms=r["ms_per_image"], probes=r["diagnostics_per_image"],
                         delta=r["mIoU"] - reference[1]["mIoU"], lo=lo, hi=hi,
                         fitted_token_fraction=sum(e["tokens_fit"] for e in episodes) / sum(e["tokens_available"] for e in episodes),
                         outside_shortlist_per_image=sum(e["fitted_outside_clean_shortlist"] for e in episodes) / n))
    csv_table(f"coverage_transfer_{dataset}.csv", rows)
    contrasts = []
    pairs = [("clean", "reference"), ("quality", "clean"), ("quality", "quality_conf"),
             ("all", "quality"), ("all", "clean")]
    if "area" in data:
        pairs += [("area", "reference"), ("area", "clean"), ("area", "quality")]
    for a, b in pairs:
        lo, hi = interval(data[a], data[b])
        contrasts.append(dict(left=a, right=b, delta=data[a][1]["mIoU"] - data[b][1]["mIoU"], lo=lo, hi=hi))
    csv_table(f"coverage_transfer_{dataset}_contrasts.csv", contrasts)
    for row in rows + contrasts:
        print(row, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=RECIPES)
    parser.add_argument("mode", choices=(*MODES, "report"))
    args = parser.parse_args()
    if args.mode == "report":
        report(args.dataset)
    else:
        run(args.dataset, args.mode)
