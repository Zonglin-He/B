"""Cross between-class and within-class weights on frozen TRACE candidates."""

from pathlib import Path
import hashlib
import json
import sys

import numpy as np

from batch_composition import blocks, composition_options, evaluate, SEED
from controls import ControlledTRACE

OUT = Path(__file__).resolve().parent
FACTORS = ("confidence", "class_only", "within_only", "quality", "equal_class", "mean_class", "equal_confidence")
CONTROLLED = {"mixed_both", "large_mixed"}
COHORTS = {
    "mixed_both": ("coco_cd", 4, None),
    "large_mixed": ("coco_cd", 16, None),
    "ade20k_fixed": ("ade20k", None, None),
    "cd_sorted": ("coco_cd", 4, None),
    "cd_shuffled": ("coco_cd", 4, 271227),
    "wb_sorted": ("waterbirds_seg", 2, None),
    "wb_sorted_b16": ("waterbirds_seg", 16, None),
}


def class_weights(quality, confidence, labels, mode):
    if mode == "quality":
        return quality
    if mode == "confidence":
        return confidence
    mass_source = quality if mode in {"class_only", "mean_class"} else confidence
    allocation = confidence if mode in {"class_only", "equal_confidence"} else quality
    output = np.empty_like(allocation)
    for category in np.unique(labels):
        group = labels == category
        total = 1.0 if mode in {"equal_class", "equal_confidence"} else mass_source[group].sum()
        within = allocation[group]
        if mode == "mean_class":
            total /= len(within)
        denominator = within.sum()
        output[group] = total * (within / denominator if denominator else np.full(len(within), 1 / len(within)))
        np.testing.assert_allclose(output[group].sum(), total, rtol=1e-12, atol=1e-15)
    return output


class FactorTRACE(ControlledTRACE):
    def evaluate_trace_views(self, images, probabilities, candidates):
        assert self.arm == "quality"
        if self.factor == "confidence":
            self.coverage(candidates)
            return [dict(row, reliability=row["confidence"]) for row in candidates]
        reference = getattr(self, "cached_scores", None)
        if reference is None:
            rows = super().evaluate_trace_views(images, probabilities, candidates)
        else:
            self.coverage(candidates)
            signatures = [(row["batch_idx"], row["class_idx"], row["component_idx"], row["area"])
                          for row in candidates]
            assert hashlib.sha256(repr(signatures).encode()).hexdigest() == reference["candidate_sha256"]
            rows = [dict(row, reliability=weight)
                    for row, weight in zip(candidates, reference["weights"], strict=True)]
        if self.factor == "quality":
            return rows
        quality = np.asarray([row["reliability"] for row in rows])
        confidence = np.asarray([row["confidence"] for row in rows])
        labels = np.asarray([self.factor_mapping[row["class_idx"]] for row in rows])
        weights = class_weights(quality, confidence, labels, self.factor)
        return [dict(row, reliability=float(weight)) for row, weight in zip(rows, weights, strict=True)]


def main():
    mode, cohort = sys.argv[1:3]
    del sys.argv[1:3]
    assert mode in FACTORS
    assert cohort in COHORTS
    if cohort == "ade20k_fixed":
        from ade20k_transfer import configure
        configure()
    args = evaluate.parse_args()
    assert args.arm == "quality" and args.transitions
    assert (args.dataset, args.batch_size, args.episode_seed) == COHORTS[cohort]
    assert not args.corruption and not args.cohort and not args.sample_episodes
    assert args.steps is None and args.lr is None and args.max_regions is None
    original_setup, original_build = evaluate.setup_data, evaluate.build_model
    spec = {}
    cache = None
    if cohort == "ade20k_fixed" and mode in {"class_only", "within_only", "equal_class"}:
        source = OUT / "weight_factor_study/ade20k_fixed_quality/quality"
        assert (source / "result.json").is_file()
        with (source / "episodes.jsonl").open() as stream:
            records = [json.loads(line) for line in stream]
        cache = {tuple(row["images"]): row for row in records}
        assert len(cache) == len(records) == 500

    def setup(options):
        result = original_setup(options)
        spec["mapping"] = result[5] or tuple(range(len(result[2])))
        return result

    def build(options, config, classes, roles):
        model, parameters = original_build(options, config, classes, roles)
        model.factor = mode
        model.factor_mapping = spec["mapping"]
        assert len(model.factor_mapping) == len(classes)
        spec["model"] = model
        return model, dict(parameters, allocation_factor=mode, factor_cohort=cohort,
                           block_seed=SEED if cohort in CONTROLLED else None,
                           **({"cached_score_reference": "ade20k_fixed_quality"} if cache is not None else {}))

    if cache is not None:
        loader = evaluate.DataLoader

        def load_cached_batches(*args, **kwargs):
            for batch in loader(*args, **kwargs):
                spec["model"].cached_scores = cache[tuple(batch["meta"]["img_path"])]
                yield batch
                del spec["model"].cached_scores

        evaluate.DataLoader = load_cached_batches

    if cohort in CONTROLLED:
        def episodes_for(options, dataset, config):
            episodes = [row for block in blocks(dataset, config)
                        for row in composition_options(block)[cohort].tolist()]
            return episodes[:1] if options.smoke else episodes
        evaluate.episodes_for = episodes_for

    evaluate.OUT = OUT / "weight_factor_study"
    evaluate.setup_data = setup
    evaluate.build_model = build
    evaluate.ControlledTRACE = FactorTRACE
    evaluate.run(args)


if __name__ == "__main__":
    main()
