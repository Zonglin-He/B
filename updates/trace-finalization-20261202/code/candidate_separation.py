"""Evaluate the class-union ablation with the full two-view TRACE recipes."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import csv
import hashlib
import json
import math
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "quality_only_supplement"
sys.path.insert(0, str(SOURCE))
import evaluate
from analyze import interval, load_cell
from controls import ControlledTRACE

SUITES = {
    "coco_object": ("mechanism_obj", 5000, 14, 34, 29, .003),
    "coco_cd": ("mechanism_cd", 500, 28, 4, 5, .0086),
    "pc60": ("fair_pc60", 5105, 9, 22, 11, .00225),
}
OUT = HERE / "candidate_separation_study"


class ClassUnionTRACE(ControlledTRACE):
    def collect_trace_candidates(self, probabilities, predictions, valid_mask=None, image_ids=None):
        batch, _, height, width = probabilities.shape
        if valid_mask is None:
            valid_mask = torch.ones((batch, height, width), dtype=torch.bool)
        if image_ids is None:
            image_ids = range(batch)
        ids = torch.as_tensor(image_ids).detach().cpu().tolist()
        valid = torch.as_tensor(valid_mask).detach().cpu().numpy().astype(bool)
        dense_queries = predictions.detach().cpu().numpy()
        candidates = defaultdict(list)
        for patch, (image, query_grid, valid_grid) in enumerate(zip(ids, dense_queries, valid, strict=True)):
            for query in np.unique(query_grid[valid_grid]).tolist():
                region = (query_grid == query) & valid_grid
                query_mask = torch.as_tensor(region, device=probabilities.device)
                confidence = probabilities[patch, query][query_mask].mean().item()
                candidates[image].append(dict(
                    batch_idx=patch, image_idx=image, class_idx=query,
                    class_name=self.classes[query], role=self.class_roles[query],
                    region=region, area=int(region.sum()), confidence=float(confidence),
                    component_idx=1,
                ))
        selected = []
        for image in sorted(candidates):
            rows = candidates[image]
            rows.sort(key=lambda row: (-row["confidence"], -row["area"], row["class_idx"], row["component_idx"]))
            selected.extend(rows[: self.trace_max_regions])
        self.candidate_coverage = dict(
            ids=ids, valid_tokens=[int(mask.sum()) for mask in valid],
            proposals_per_input=[len(np.unique(g[m])) for g, m in zip(dense_queries, valid, strict=True)],
        )
        return selected


def coverage(model):
    info = model.candidate_coverage
    per_input = [0] * len(info["ids"])
    covered = [0] * len(info["ids"])
    keys = set()
    for row in model.last_candidate_stats:
        patch = row["batch_idx"]
        key = patch, row["class_idx"]
        assert key not in keys
        keys.add(key)
        per_input[patch] += 1
        covered[patch] += row["area"]
    assert all(c <= d for c, d in zip(covered, info["valid_tokens"], strict=True))
    assert info["ids"] == list(range(len(info["ids"]))), "Expected one model input per image at the recorded resize"
    return dict(candidate_coverage=[
        dict(selected=int(n), covered_tokens=c, valid_tokens=v, proposed_queries=p)
        for n, c, v, p in zip(per_input, covered, info["valid_tokens"], info["proposals_per_input"], strict=True)
    ])


def connected_mask_digest(model):
    digest = hashlib.sha256()
    for row in model.last_candidate_stats:
        key = row["batch_idx"], row["class_idx"], row["component_idx"]
        digest.update(repr(key).encode())
        digest.update(row["region"].tobytes())
    return dict(candidate_mask_sha256=digest.hexdigest())


def recorded(dataset):
    name, images, batch, k, steps, lr = SUITES[dataset]
    path = SOURCE / name / "quality/protocol.json"
    ref = json.loads(path.read_text())
    assert ref["dataset"] == dataset and ref["images"] == images and ref["backbone"] == "ViT-L/14"
    assert ref["dataset_config"]["batch_size"] == batch
    method = ref["method_config"]
    assert [method[key] for key in ("trace_max_regions", "steps", "lr", "trace_view_batch_size")] == [k, steps, lr, 8]
    assert method["trace_reliability_mode"] == "two-view" and method["cls_entropy_weight"] == 0
    return name, ref


def run(dataset, arm="quality"):
    name, ref = recorded(dataset)
    is_union = arm == "quality"
    assert is_union or dataset == "pc60"
    sys.argv[:] = [sys.argv[0], name, dataset, arm, "--transitions"]
    original_episodes, original_model = evaluate.episodes_for, evaluate.build_model

    def ordered(args, ds, cfg):
        episodes = original_episodes(args, ds, cfg)
        paths = [[str(ds.samples[i][0]) for i in episode] for episode in episodes]
        assert hashlib.sha256(json.dumps(paths).encode()).hexdigest() == ref["order_sha256"]
        assert json.loads(json.dumps(cfg, default=str)) == ref["dataset_config"]
        return episodes

    def model(args, cfg, classes, roles):
        assert list(classes) == ref["queries"]
        device_model, actual = original_model(args, cfg, classes, roles)
        assert isinstance(device_model, ClassUnionTRACE) == is_union
        assert json.loads(json.dumps(actual, default=str)) == ref["method_config"]
        if is_union:
            actual = dict(actual, candidate_partition="per_input_predicted_query_union_before_top_k")
        return device_model, actual

    evaluate.ControlledTRACE = ClassUnionTRACE if is_union else ControlledTRACE
    evaluate.episodes_for = ordered
    evaluate.build_model = model
    evaluate.OUT = OUT
    evaluate.run(evaluate.parse_args(), episode_details=coverage if is_union else connected_mask_digest)


def compare(full, union):
    # Candidate masks intentionally differ. Keep the evaluator's paired episode checks.
    without_signatures = [dict((k, v) for k, v in row.items() if k != "candidate_sha256") for row in union[2]]
    return interval(full, (union[0], union[1], without_signatures, union[3]))


def summarize():
    rows = []
    for ds, (name, n, batch, k, steps, _) in SUITES.items():
        full = load_cell(SOURCE / name / "quality/result.json")
        union = load_cell(OUT / name / "quality/result.json")
        for field in ("dataset", "backbone", "split", "episode_seed", "sample_episodes",
                      "dataset_config", "vocabulary", "queries", "order_sha256", "images"):
            assert full[0][field] == union[0][field]
        method = union[0]["method_config"].copy()
        assert method.pop("candidate_partition") == "per_input_predicted_query_union_before_top_k"
        assert method == full[0]["method_config"]
        sample_rows = []
        for baseline, merged in zip(full[2], union[2], strict=True):
            assert baseline["images"] == merged["images"]
            records = merged["candidate_coverage"]
            assert len(merged["images"]) == len(records) <= batch
            assert merged["steps"] == baseline["steps"] == steps
            assert merged["selected_candidates"] == sum(r["selected"] for r in records)
            assert merged["diagnostics"] == 2 * merged["selected_candidates"]
            view_batch = method["trace_view_batch_size"]
            assert merged["visual_calls"] == steps + 2 + math.ceil(merged["diagnostics"] / view_batch)
            assert merged["visual_inputs"] == (steps + 2) * len(records) + merged["diagnostics"]
            for image, item in zip(merged["images"], records, strict=True):
                assert 0 < item["selected"] == min(k, item["proposed_queries"])
                assert 0 < item["covered_tokens"] <= item["valid_tokens"]
                sample_rows.append(dict(image=image, **item, coverage_fraction=item["covered_tokens"]/item["valid_tokens"]))
        assert len(sample_rows) == n
        with (OUT / f"{ds}_images.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(sample_rows[0]))
            writer.writeheader()
            writer.writerows(sample_rows)
        lo, hi = compare(full, union)
        rows.append(dict(dataset=ds, images=n, full_mIoU=full[1]["mIoU"], class_union_mIoU=union[1]["mIoU"],
                         full_minus_union=full[1]["mIoU"] - union[1]["mIoU"], ci95_lower=lo, ci95_upper=hi,
                         full_selected_per_image=full[1]["selected_candidates"]/n,
                         class_union_selected_per_image=sum(x["selected"] for x in sample_rows)/n,
                         class_union_token_coverage=sum(x["covered_tokens"] for x in sample_rows) /
                         sum(x["valid_tokens"] for x in sample_rows),
                         order_sha256=full[0]["order_sha256"]))
    with (OUT / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row, flush=True)


def summarize_pc60():
    name, n, _, _, steps, _ = SUITES["pc60"]
    full = load_cell(SOURCE / name / "quality/result.json")
    union, confidence, uniform = (load_cell(OUT / name / arm / "result.json")
                                  for arm in ("quality", "confidence", "uniform"))
    for cell in (union, confidence, uniform):
        for key in ("dataset", "backbone", "split", "episode_seed", "sample_episodes",
                    "dataset_config", "vocabulary", "queries", "order_sha256", "images"):
            assert cell[0][key] == full[0][key]
        recipe = cell[0]["method_config"].copy()
        if cell is union:
            assert recipe.pop("candidate_partition") == "per_input_predicted_query_union_before_top_k"
        assert recipe == full[0]["method_config"]
    for q, p, u in zip(full[2], confidence[2], uniform[2], strict=True):
        assert q["images"] == p["images"] == u["images"]
        assert q["steps"] == p["steps"] == u["steps"] == steps
        assert q["selected_candidates"] == p["selected_candidates"] == u["selected_candidates"]
        assert p["candidate_sha256"] == u["candidate_sha256"]
        assert p["candidate_mask_sha256"] == u["candidate_mask_sha256"]
        assert p["diagnostics"] == u["diagnostics"] == 0
        assert len(p["weights"]) == len(u["weights"]) == u["selected_candidates"]
        assert all(0 < value <= 1.0 for value in p["weights"])
        assert all(value == 1.0 for value in u["weights"])
    rows = []
    for variant, cell in (
        ("w/o Candidate Separation", union),
        ("w/o Source Tracing", confidence),
        ("w/o Reliability Weighting", uniform),
        ("Full TRACE", full),
    ):
        lo, hi = compare(full, cell) if cell is union else interval(full, cell)
        rows.append(dict(variant=variant, images=n, mIoU=cell[1]["mIoU"],
                         full_minus_variant=full[1]["mIoU"]-cell[1]["mIoU"],
                         ci95_lower=lo, ci95_upper=hi, order_sha256=full[0]["order_sha256"],
                         reference_origin="existing fair_pc60" if cell is full else "new evaluation"))
    with (OUT / "pc60_ablation.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row, flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("run", "summarize", "summarize-pc60"))
    p.add_argument("dataset", nargs="?", choices=SUITES)
    p.add_argument("arm", nargs="?", choices=("quality", "confidence", "uniform"), default="quality")
    args = p.parse_args()
    if args.command == "run":
        run(args.dataset, args.arm)
    elif args.command == "summarize-pc60":
        summarize_pc60()
    else:
        summarize()
