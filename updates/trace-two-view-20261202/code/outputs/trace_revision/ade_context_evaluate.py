"""Re-evaluate fixed ADE20K methods and accumulate class-present context IoU."""

from collections import defaultdict
import csv
import hashlib
import json

import numpy as np

from ade_context_manifest import CLASSES
from ade20k_transfer import OUT, configure, evaluate


def class_strata():
    source = OUT / "ade_context_manifest.csv"
    groups = defaultdict(list)
    for row in csv.DictReader(source.open()):
        group = ("typical", "atypical").index(row["group"])
        groups[row["image"]].append((group, int(row["label"]),
                                    int(row["class_pixels"]), int(row["valid_pixels"])))
    return groups, hashlib.sha256(source.read_bytes()).hexdigest()


def conditional_counts(groups, batch, predicted):
    counts = np.zeros((2, 2, CLASSES), dtype=np.int64)
    for name, pred, target in zip(batch["meta"]["img_path"], predicted, batch["gt"], strict=True):
        if name not in groups:
            continue
        meter = evaluate.SegmentationMetrics(CLASSES)
        meter.update(pred, target[0])
        observed = int(meter.target.sum())
        for group, label, class_pixels, valid_pixels in groups[name]:
            assert int(meter.target[label]) == class_pixels and observed == valid_pixels
            counts[group, 0, label] += int(meter.intersection[label])
            counts[group, 1, label] += int(meter.union[label])
    return counts


def main():
    configure()
    args = evaluate.parse_args()
    assert args.arm in {"quality", "confidence", "uniform", "mlmp"}
    assert args.dataset == "ade20k" and args.backbone == "ViT-L/14"
    assert args.steps is None and args.lr is None and args.max_regions is None
    assert args.batch_size is None and args.episode_seed is None and args.sample_episodes is None
    assert not args.transitions and not args.corruption and args.cohort is None
    evaluate.OUT = OUT / "ade_context_study"
    destination = evaluate.OUT / args.name / args.arm
    destination.mkdir(parents=True, exist_ok=True)
    result = destination / "result.json"
    records = destination / "context_episodes.jsonl"
    assert not result.exists() or records.exists(), "Missing context counts for a finished aggregate run"
    strata, digest = class_strata()
    raw_build, raw_loader, raw_predictions = evaluate.build_model, evaluate.DataLoader, evaluate.predictions
    image_labels = None

    def build(opts, config, queries, roles):
        model, parameters = raw_build(opts, config, queries, roles)
        return model, dict(parameters, context_manifest_sha256=digest)

    def capture(*arguments):
        nonlocal image_labels
        image_labels = list(raw_predictions(*arguments))
        return iter(image_labels)

    def count_after_timing(*arguments, **kwargs):
        with records.open("w") as stream:
            for batch in raw_loader(*arguments, **kwargs):
                yield batch
                counts = conditional_counts(strata, batch, image_labels)
                print(json.dumps(dict(images=batch["meta"]["img_path"], counts=counts.tolist())),
                      file=stream, flush=True)

    evaluate.build_model = build
    evaluate.DataLoader = count_after_timing
    evaluate.predictions = capture
    evaluate.run(args)


if __name__ == "__main__":
    main()
