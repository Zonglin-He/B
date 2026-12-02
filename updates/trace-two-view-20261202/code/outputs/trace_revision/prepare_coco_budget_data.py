"""Materialize a fixed COCO train2017 calibration cohort for both methods."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import json
import re
import time

import numpy as np
from PIL import Image
from pycocotools import mask as masks

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1] / "data"
TARGET = DATA / "coco_budget_calibration"
ARCHIVE = DATA / ".downloads/annotations_trainval2017.zip"
VALIDATION = DATA / "coco_mlmp"
SEED = 27821
SIZE = 560
URL = "https://s3.amazonaws.com/images.cocodataset.org/train2017/"


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def publish(path, value):
    waiting = path.with_suffix(".part")
    waiting.write_text(json.dumps(value, indent=2) + "\n")
    waiting.replace(path)


def rasterize(image, annotations, category):
    h, w = image["height"], image["width"]
    output = np.zeros((h, w), dtype=np.uint8)
    for region in sorted(annotations, key=lambda row: row["area"], reverse=True):
        shape = region["segmentation"]
        encoded = shape if isinstance(shape, dict) and isinstance(shape["counts"], str) else masks.frPyObjects(
            shape, h, w)
        mask = masks.decode(encoded)
        if mask.ndim == 3:
            mask = mask.any(axis=2)
        output[mask.astype(bool)] = category[region["category_id"]]
    return output


def image_bytes(path, record):
    name = record["file_name"]
    assert re.fullmatch(r"\d{12}\.jpg", name)
    for attempt in range(6):
        try:
            if path.is_file():
                payload = path.read_bytes()
            else:
                with urlopen(URL + name, timeout=25) as response:
                    payload = response.read()
            with Image.open(BytesIO(payload)) as image:
                assert image.format == "JPEG" and image.size == (record["width"], record["height"])
                image.verify()
            return payload
        except Exception:
            if attempt == 5:
                raise
            time.sleep(attempt + 1)
    raise AssertionError("unreachable")


def main():
    images_dir = TARGET / "images/train2017"
    labels_dir = TARGET / "annotations/train2017"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    print("Reading the official COCO annotation archive.", flush=True)
    with ZipFile(ARCHIVE) as archive:
        val = json.loads(archive.read("annotations/instances_val2017.json"))
        train = json.loads(archive.read("annotations/instances_train2017.json"))
    val_ids = {row["id"] for row in val["images"]}
    cd = json.loads((DATA / "coco_cd_ovss/annotations/instances_test_balanced.json").read_text())
    excluded = val_ids | {row["id"] for row in cd["images"]}
    train_images = {row["id"]: row for row in train["images"]}
    assert len(val_ids) == 5000 and len(train_images) == 118287
    eligible = sorted(train_images.keys() - excluded)
    selected = sorted(np.random.default_rng(SEED).choice(eligible, size=SIZE, replace=False).tolist())
    assert len(selected) == SIZE and not (set(selected) & excluded)
    selection = dict(dataset="COCO train2017", seed=SEED, images=SIZE, ids=selected,
                     exclusions=["COCO val2017", "COCO-CD test_balanced"],
                     image_source=URL, annotation_archive_sha256=digest(ARCHIVE))
    frozen_selection = TARGET / "selection.json"
    if frozen_selection.is_file():
        assert json.loads(frozen_selection.read_text()) == selection
    else:
        publish(frozen_selection, selection)
    ordered = [train_images[index] for index in selected]
    category = {row["id"]: i for i, row in enumerate(sorted(train["categories"], key=lambda x: x["id"]), 1)}
    assert len(category) == 80 and train["categories"] == val["categories"]
    current = defaultdict(list)
    selected_set = set(selected)
    for row in train["annotations"]:
        if row["image_id"] in selected_set:
            current[row["image_id"]].append(row)

    def make_pair(record):
        image_path = images_dir / record["file_name"]
        label_path = labels_dir / (image_path.stem + "_instanceTrainIds.png")
        payload = image_bytes(image_path, record)
        if not image_path.is_file():
            staging = image_path.with_suffix(".part")
            staging.write_bytes(payload)
            staging.replace(image_path)
        labels = rasterize(record, current[record["id"]], category)
        staging = label_path.with_suffix(".part")
        Image.fromarray(labels).save(staging, format="PNG")
        staging.replace(label_path)
        return dict(id=record["id"], image=image_path.name, mask=label_path.name,
                    image_sha256=sha256(payload).hexdigest(), mask_sha256=digest(label_path))

    print("Downloading the 560 selected training images and rasterizing annotations.", flush=True)
    with ThreadPoolExecutor(16) as pool:
        pairs = []
        for number, row in enumerate(pool.map(make_pair, ordered), 1):
            pairs.append(row)
            if number % 70 == 0:
                print(f"Verified {number}/{SIZE} image-mask pairs.", flush=True)
    hashes = {row["image_sha256"] for row in pairs}
    assert len(hashes) == SIZE
    for group in (VALIDATION / "images/val2017", DATA / "coco_cd_ovss/images"):
        with ThreadPoolExecutor(10) as pool:
            assert not (set(pool.map(digest, sorted(group.rglob("*.jpg")))) & hashes)
    # Check the same converter against the masks used by the validation evaluator.
    probe_ids = set(np.random.default_rng(SEED + 1).choice(sorted(val_ids), size=64, replace=False).tolist())
    val_anns = defaultdict(list)
    for row in val["annotations"]:
        if row["image_id"] in probe_ids:
            val_anns[row["image_id"]].append(row)
    for image in val["images"]:
        if image["id"] in probe_ids:
            name = Path(image["file_name"]).stem + "_instanceTrainIds.png"
            with Image.open(VALIDATION / "annotations/val2017" / name) as source:
                assert np.array_equal(rasterize(image, val_anns[image["id"]], category), np.asarray(source)), name
    publish(TARGET / "manifest.json", dict(selection=selection, pairs=pairs, val_masks_checked=64,
                                           observed_image_hash_overlap=0))
    print("COCO train2017 calibration manifest verified.", flush=True)


if __name__ == "__main__":
    main()
