"""Offline candidate-purity reference using semantic masks on the chosen regions."""

from pathlib import Path
import sys

import numpy as np

from budget_views import choose_episodes, evaluate
from controls import ControlledTRACE

OUT = Path(__file__).resolve().parent


def token_label_counts(truth, token_shape, classes):
    height, width = truth.shape
    rows, cols = token_shape
    locations = (np.arange(height) * rows // height)[:, None] * cols
    locations = locations + np.arange(width) * cols // width
    valid = (truth >= 0) & (truth < classes)
    indices = locations[valid] * classes + truth[valid]
    return np.bincount(indices, minlength=rows * cols * classes).reshape(rows, cols, classes)


class OracleTRACE(ControlledTRACE):
    def evaluate_trace_views(self, images, probabilities, candidates):
        reference = None
        if self.match_class_mass:
            reference = super().evaluate_trace_views(images, probabilities, candidates)
        else:
            self.coverage(candidates)
        assert len(images) == len(self.oracle_label_masks)
        counts = {}
        scored = []
        for row in candidates:
            i = row["image_idx"]
            assert row["batch_idx"] == i
            if i not in counts:
                label = self.oracle_label_masks[i][0].cpu().numpy()
                counts[i] = token_label_counts(label, row["region"].shape, len(self.oracle_vocabulary))
            inside = counts[i][row["region"]].sum(axis=0)
            denominator = int(inside.sum())
            matching = int(inside[self.oracle_mapping[row["class_idx"]]])
            quality = matching / denominator if denominator else 0.0
            scored.append(dict(row, reliability=quality, oracle_valid_pixels=denominator,
                               oracle_matching_pixels=matching))
        if reference is not None:
            scores = np.array([row["reliability"] for row in scored])
            trace_weights = np.array([row["reliability"] for row in reference])
            canonical = np.array([self.oracle_mapping[row["class_idx"]] for row in scored])
            for label in np.unique(canonical):
                group = canonical == label
                mass = trace_weights[group].sum()
                purity_mass = scores[group].sum()
                scores[group] = scores[group] * (mass / purity_mass) if purity_mass else trace_weights[group]
                np.testing.assert_allclose(scores[group].sum(), mass, rtol=1e-12)
            for row, score in zip(scored, scores, strict=True):
                row["reliability"] = float(score)
        return scored


if __name__ == "__main__":
    match_class_mass = "--match-class-mass" in sys.argv
    if match_class_mass:
        sys.argv.remove("--match-class-mass")
    args = evaluate.parse_args()
    assert args.dataset in {"coco_cd", "coco_object"}
    assert args.arm in {"quality", "confidence", "uniform"} and args.transitions and not args.audit_candidates
    assert args.max_regions is None and args.steps is None and args.lr is None
    assert not match_class_mass or (args.dataset == "coco_cd" and args.arm == "quality")
    if args.arm != "quality":
        assert args.dataset == "coco_cd"
        evaluate.OUT = OUT / "oracle_study"
        evaluate.run(args)
        sys.exit()
    original_build = evaluate.build_model
    original_setup = evaluate.setup_data
    loader = evaluate.DataLoader
    design = {}

    def setup(args):
        result = original_setup(args)
        design["vocabulary"] = result[2]
        design["mapping"] = result[5] or tuple(range(len(result[2])))
        return result

    def build(args, cfg, classes, roles):
        model, parameters = original_build(args, cfg, classes, roles)
        model.oracle_vocabulary = design["vocabulary"]
        model.oracle_mapping = design["mapping"]
        model.match_class_mass = match_class_mass
        assert len(model.oracle_mapping) == len(classes)
        assert min(model.oracle_mapping) >= 0 and max(model.oracle_mapping) < len(model.oracle_vocabulary)
        design["model"] = model
        parameters = dict(parameters, uses_pixel_labels_for_weights=True,
                          oracle_mask_projection="nearest_to_evaluation_grid", oracle_zero_valid_support=0)
        if match_class_mass:
            parameters["fixed_canonical_class_mass"] = "two_view_trace"
        return model, parameters

    def labeled_batches(*args, **kwargs):
        model = design["model"]
        for batch in loader(*args, **kwargs):
            model.oracle_label_masks = batch["gt"]
            yield batch
            del model.oracle_label_masks

    if args.dataset == "coco_object":
        evaluate.episodes_for = choose_episodes(evaluate.episodes_for, "pilot")
    evaluate.setup_data = setup
    evaluate.build_model = build
    evaluate.DataLoader = labeled_batches
    evaluate.ControlledTRACE = OracleTRACE
    evaluate.OUT = OUT / "oracle_study"
    evaluate.run(args)
