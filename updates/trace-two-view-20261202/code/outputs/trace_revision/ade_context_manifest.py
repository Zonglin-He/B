"""Derive label-only class-context strata from the ADE20K training archive."""

from io import BytesIO
from zipfile import ZipFile
import csv
import json

import numpy as np
from PIL import Image

from ade20k_transfer import DATA, OUT, official_classes

SEED = 15167
CLASSES = 150
MIN_AREA = 0.01
MIN_TRAIN = 120
MIN_CALIBRATION = 30
MIN_EVALUATION = 8
CONTEXT_PRIOR_IMAGES = 10
QUANTILES = (0.20, 0.80)


def pixel_histogram(source):
    with Image.open(source) as image:
        labels = np.asarray(image.resize((224, 224), Image.Resampling.NEAREST))
    assert labels.ndim == 2
    return np.bincount(labels.ravel(), minlength=CLASSES + 1)[1:CLASSES + 1]


def training_histograms():
    with ZipFile(DATA.with_suffix(".zip")) as archive:
        paths = sorted(name for name in archive.namelist()
                       if name.startswith("ADEChallengeData2016/annotations/training/") and name.endswith(".png"))
        assert len(paths) == 20210 and len(set(paths)) == len(paths)
        return np.stack([pixel_histogram(BytesIO(archive.read(path))) for path in paths])


def context(histogram, label):
    exclusive = histogram.astype(np.float64)
    exclusive[:, label] = 0
    remainder = exclusive.sum(axis=1, keepdims=True)
    assert (remainder > 0).all()
    return exclusive / remainder


def js_divergence(distributions, prototype):
    middle = (distributions + prototype) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        own = np.where(distributions > 0, distributions * np.log(distributions / middle), 0)
        base = np.where(prototype > 0, prototype * np.log(prototype / middle), 0)
    return (own + base).sum(axis=1) / 2


def make_strata():
    hist = training_histograms()
    order = np.random.default_rng(SEED).permutation(len(hist))
    split = len(order) * 4 // 5
    fit_hist, calibration_hist = hist[order[:split]], hist[order[split:]]
    paths = sorted((DATA / "annotations" / "validation").glob("*.png"))
    assert len(paths) == 2000
    eval_hist = np.stack([pixel_histogram(path) for path in paths])
    class_names = official_classes()
    assert len(class_names) == CLASSES
    strata, class_summary = [], []
    for label, name in enumerate(class_names):
        def eligible(matrix):
            fraction = matrix[:, label] / matrix.sum(axis=1).clip(min=1)
            return (fraction >= MIN_AREA) & (fraction < 1)
        fit = eligible(fit_hist)
        calibrate = eligible(calibration_hist)
        test = eligible(eval_hist)
        if fit.sum() < MIN_TRAIN or calibrate.sum() < MIN_CALIBRATION:
            continue
        global_fit = fit_hist.sum(axis=0, keepdims=True)
        prior = context(global_fit, label)[0]
        estimator = context(fit_hist[fit], label)
        prototype = (estimator.sum(axis=0) + CONTEXT_PRIOR_IMAGES * prior) / (len(estimator) + CONTEXT_PRIOR_IMAGES)
        distance = js_divergence(context(calibration_hist[calibrate], label), prototype)
        lower, upper = np.quantile(distance, QUANTILES)
        if lower >= upper:
            continue
        eval_dist = js_divergence(context(eval_hist[test], label), prototype)
        evaluate_indices = np.flatnonzero(test)
        groups = {
            "typical": eval_dist <= lower,
            "atypical": eval_dist >= upper,
        }
        if min(count.sum() for count in groups.values()) < MIN_EVALUATION:
            continue
        class_summary.append(dict(label=label, name=name, fit=int(fit.sum()),
                                  threshold_calibration=int(calibrate.sum()),
                                  cutoff_typical=float(lower), cutoff_atypical=float(upper),
                                  typical=int(groups["typical"].sum()), atypical=int(groups["atypical"].sum())))
        for group, admitted in groups.items():
            for index, distance in zip(evaluate_indices[admitted], eval_dist[admitted], strict=True):
                path = paths[index]
                image = DATA / "images" / "validation" / path.with_suffix(".jpg").name
                assert image.is_file()
                strata.append(dict(image=str(image), label=label, group=group, distance=float(distance),
                                   class_pixels=int(eval_hist[index, label]), valid_pixels=int(eval_hist[index].sum())))
    assert len({(row["image"], row["label"]) for row in strata}) == len(strata)
    manifest = OUT / "ade_context_manifest.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(strata[0]))
        writer.writeheader()
        writer.writerows(strata)
    audit = dict(seed=SEED, fit_images=len(fit_hist), calibration_images=len(calibration_hist),
                 val_images=len(paths), source_archive_sha256=(DATA.parent / "archive.sha256").read_text().split()[0],
                 context_min_area=MIN_AREA, context_prior_images=CONTEXT_PRIOR_IMAGES, quantiles=QUANTILES,
                 min_train=MIN_TRAIN, min_calibration=MIN_CALIBRATION, min_eval_per_stratum=MIN_EVALUATION,
                 conditioning="Jensen-Shannon divergence of the non-class semantic label distribution",
                 labels=class_summary)
    (OUT / "ade_context_manifest.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"{len(class_summary)} classes and {len(strata)} class/image pairs on ADE20K.")


if __name__ == "__main__":
    make_strata()
