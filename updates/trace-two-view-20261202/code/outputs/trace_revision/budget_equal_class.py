"""Test equal class totals at the previously selected packed COCO Object setting."""

from pathlib import Path

import numpy as np

import budget_views as packed

evaluate = packed.evaluate
OUT = Path(__file__).resolve().parent


class EqualClassPackedTRACE(packed.PackedTRACE):
    def evaluate_trace_views(self, images, probabilities, candidates):
        rows = super().evaluate_trace_views(images, probabilities, candidates)
        labels = np.array([self.canonical[row["class_idx"]] for row in rows])
        weights = np.array([row["reliability"] for row in rows])
        mass = np.bincount(labels, weights=weights)[labels]
        supply = np.bincount(labels)[labels]
        equalized = np.divide(weights, mass, out=1.0 / supply, where=mass > 0)
        return [dict(row, reliability=float(value)) for row, value in zip(rows, equalized, strict=True)]


def main():
    args = evaluate.parse_args()
    assert args.dataset == "coco_object" and args.arm == "quality"
    assert args.max_regions == 12 and args.steps == 4 and args.lr is None
    assert not args.sample_episodes and not args.episode_seed and not args.corruption
    assert not args.transitions and not args.smoke
    raw_setup, raw_build = evaluate.setup_data, evaluate.build_model
    spec = {}

    def setup(args):
        data = raw_setup(args)
        assert data[5] is not None and data[0]["batch_size"] == 14
        spec["canonical"] = tuple(data[5])
        return data

    def build(args, config, classes, roles):
        model, parameters = raw_build(args, config, classes, roles)
        model.canonical = spec["canonical"]
        return model, dict(parameters, allocation_factor="equal_class",
                           implementation="packed", assignment="shared", pilot_excluded=True)

    packed.assignment = "shared"
    evaluate.OUT = OUT / "budget_equal_class_study"
    evaluate.setup_data = setup
    evaluate.build_model = build
    evaluate.episodes_for = packed.choose_episodes(evaluate.episodes_for, "holdout")
    evaluate.ControlledTRACE = EqualClassPackedTRACE
    evaluate.run(args)


if __name__ == "__main__":
    main()
