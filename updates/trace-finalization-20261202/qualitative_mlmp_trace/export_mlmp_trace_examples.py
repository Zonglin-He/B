"""Export one matched MLMP and TRACE segmentation case per benchmark."""

from argparse import Namespace
from pathlib import Path
import csv
import hashlib
import json
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

from export_segmentation_examples import (
    FONTS, HERE, SOURCE, evaluate, image_scores, load_cell, mean_iou, palette, representative,
)
from trace_ovss.data.datasets import CLIP_MEAN, CLIP_STD, trace_collate
from trace_ovss.evaluation import SegmentationMetrics

OUT = HERE / "mlmp_trace_examples"
PLOTS = HERE / "figures"
CACHED = HERE / "segmentation_examples"
ARMS = ("mlmp", "quality")
CASES = (
    ("COCO Object", "coco_object", "mechanism_obj", 5000, 14, "coco_object_gain", "mechanism_obj"),
    ("COCO-Stuff", "coco_stuff", "fair_coco_stuff", 5000, 5, None, None),
    ("COCO-CD", "coco_cd", "matched_cd_b28", 500, 28, "coco_cd_gain", "mechanism_cd"),
    ("Waterbirds-Seg", "waterbirds_seg", "heldout_wb_b16", 2568, 16, None, None),
)


def as_json(obj):
    return json.loads(json.dumps(obj, default=str))


def matching_protocol(a, b):
    keys = ("dataset", "backbone", "split", "episode_seed", "sample_episodes", "dataset_config",
            "vocabulary", "queries", "order_sha256", "images")
    assert all(a[key] == b[key] for key in keys)


def record_counts(pred, gt, classes):
    meter = SegmentationMetrics(classes)
    for prediction, truth in zip(pred, gt, strict=True):
        meter.update(prediction, truth)
    return evaluate.tensor_counts(meter)


def run_arm(args, cell, episode, dataset_setup, indices, gt):
    """Capture final masks from the original evaluator on one complete episode."""
    proto, _, rows, _ = cell
    recipe = proto["method_config"]
    options = Namespace(**vars(args))
    options.name = "qualitative_replay"
    options.arm = proto["arm"]
    options.lr = recipe["lr"]
    options.steps = recipe["steps"]
    options.max_regions = recipe.get("trace_max_regions")
    options.transitions = proto["transitions"]
    options.audit_candidates = False
    options.corruption = None

    collected = []
    raw_predictions = evaluate.predictions

    def capture(*args, **kwargs):
        values = list(raw_predictions(*args, **kwargs))
        collected.append(values)
        yield from values

    with TemporaryDirectory(prefix="trace-episode-replay-") as root:
        out = Path(root)
        with patch.multiple(evaluate, OUT=out, predictions=capture,
                            setup_data=lambda _: dataset_setup,
                            episodes_for=lambda *_: [indices]):
            evaluate.run(options)
        replay = load_cell(out / options.name / options.arm / "result.json")
    assert replay[0]["method_config"] == recipe
    assert replay[0]["dataset_config"] == proto["dataset_config"]
    assert replay[0]["vocabulary"] == proto["vocabulary"] and replay[0]["queries"] == proto["queries"]
    fresh, = replay[2]
    archived = rows[episode]
    assert fresh["images"] == archived["images"] and fresh["steps"] == archived["steps"]
    assert len(collected) == 1 + int(proto["transitions"])
    predictions = collected[-1]
    counts = fresh["counts"]
    assert record_counts(predictions, gt, len(proto["vocabulary"])) == counts
    expected = archived["counts"]
    delta = np.abs(np.asarray(counts) - np.asarray(expected)).sum(axis=1)
    audit = dict(mode="replayed with original evaluator", exact_counts_match=counts==expected,
                 archived_counts=expected, replay_counts=counts,
                 absolute_count_differences=delta.tolist(),
                 archived_mIoU=float(mean_iou(expected)), replay_mIoU=float(mean_iou(counts)))
    print(proto["name"], proto["arm"], "episode", episode, "count differences", delta.tolist(),
          "mIoU delta", round(audit["replay_mIoU"]-audit["archived_mIoU"],6), flush=True)
    torch.cuda.empty_cache()
    return predictions, audit


def recover_cached(key, suite, cells, rows, episode, position, gt):
    entry = rows[key]
    old = load_cell(SOURCE / suite / "quality/result.json")
    quality = cells["quality"]
    matching_protocol(old[0], quality[0])
    assert old[0]["method_config"] == quality[0]["method_config"]
    assert entry["order_sha256"] == quality[0]["order_sha256"]
    assert entry["episode_index"] == episode
    old_row, required = old[2][episode], quality[2][episode]
    assert old_row["images"] == required["images"]
    assert [Path(p).name for p in old_row["images"]] == entry["episode_images"]
    assert Path(required["images"][position]).name == entry["image_name"]
    assert old_row["counts"] == required["counts"]
    root = CACHED / key
    with Image.open(root / "gt.png") as im:
        assert np.array_equal(np.asarray(im), gt.numpy())
    with Image.open(root / "trace.png") as im:
        prediction = np.array(im, dtype=np.uint8)
    assert prediction.shape == tuple(gt.shape)
    assert int(prediction.max()) < len(quality[0]["vocabulary"])
    observed = image_scores(([prediction], [prediction]), [gt.numpy()])[0]["quality"]
    assert abs(observed - entry["image_gt_present_foreground_iou"]["quality"]) < 1e-9
    return torch.as_tensor(prediction, dtype=torch.long)


def export(item, cache):
    title, dataset_name, suite, total, batch, key, origin = item
    cells = {arm: load_cell(SOURCE / suite / arm / "result.json") for arm in ARMS}
    ref = cells["quality"][0]
    matching_protocol(cells["mlmp"][0], ref)
    assert (ref["dataset"], ref["images"], ref["dataset_config"]["batch_size"]) == (dataset_name, total, batch)
    assert ref["split"] == "official" and ref["backbone"] == "ViT-L/14"
    assert ref["method_config"]["trace_reliability_mode"] == "two-view"
    args = Namespace(dataset=dataset_name, split=ref["split"], cohort=ref.get("cohort"),
                     batch_size=batch, backbone=ref["backbone"], episode_seed=ref["episode_seed"],
                     sample_episodes=ref["sample_episodes"], smoke=False)
    dataset_setup = evaluate.setup_data(args)
    cfg, ds, vocab, queries, roles, mapping, groups = dataset_setup
    assert list(vocab) == ref["vocabulary"] and list(queries) == ref["queries"]
    assert as_json(cfg) == ref["dataset_config"]
    assert len(ds) == total
    if dataset_name == "waterbirds_seg":
        assert len(groups) == 2568
    episodes = evaluate.episodes_for(args, ds, cfg)
    ordered = [[str(ds.samples[i][0]) for i in episode] for episode in episodes]
    assert hashlib.sha256(json.dumps(ordered).encode()).hexdigest() == ref["order_sha256"]
    assert all(ordered == [r["images"] for r in cell[2]] for cell in cells.values())

    if key:
        cached = cache[key]
        episode = cached["episode_index"]
        position = cached["episode_images"].index(cached["image_name"])
    else:
        episode_delta = mean_iou(cells["quality"][3]) - mean_iou(cells["mlmp"][3])
        episode = representative(episode_delta, np.array([len(e) == batch for e in ordered]))

    loader = DataLoader(ds, batch_sampler=[episodes[episode]], num_workers=2,
                        collate_fn=trace_collate, pin_memory=True)
    data, = loader
    assert data["meta"]["img_path"] == ordered[episode] and len(ordered[episode]) == batch
    assert len(data["img_patches"]) == batch
    gt = [value[0] for value in data["gt"]]
    mlmp, mlmp_audit = run_arm(args, cells["mlmp"], episode, dataset_setup, episodes[episode], gt)
    if key:
        pred = {"mlmp": mlmp[position], "quality": recover_cached(key, origin, cells, cache, episode, position, gt[position])}
        trace_source = f"Verified mask from {origin}/quality, case {key}"
        trace_audit = dict(mode="reused previously verified output",
                           archive_agrees_with_source_episode=True,
                           archived_counts=cells["quality"][2][episode]["counts"])
        selection = "Reuse verified TRACE mask from the previous qualitative case"
    else:
        trace, trace_audit = run_arm(args, cells["quality"], episode, dataset_setup, episodes[episode], gt)
        counts = {arm:[record_counts([pred], [truth], len(vocab)) for pred, truth in zip(p, gt, strict=True)]
                  for arm,p in (("mlmp", mlmp), ("quality", trace))}
        delta = mean_iou(counts["quality"]) - mean_iou(counts["mlmp"])
        foreground = [bool(((g>0 if vocab[0]=="background" else g>=0) & (g<len(vocab))).any()) for g in gt]
        position = representative(delta, np.isfinite(delta) & np.array(foreground))
        pred = {"mlmp": mlmp[position], "quality": trace[position]}
        trace_source = f"Replayed {suite}/quality"
        selection = "Median paired episode mIoU difference among full batches, then median paired image mIoU difference among images with ground-truth foreground"

    source = Path(ordered[episode][position])
    directory = OUT / dataset_name
    directory.mkdir(parents=True, exist_ok=True)
    original = "original" + source.suffix.lower()
    shutil.copyfile(source, directory / original)
    shown = data["img_patches"][position] * CLIP_STD + CLIP_MEAN
    rgb = Image.fromarray(shown.permute(1, 2, 0).round().clamp(0, 255).byte().numpy())
    rgb.save(directory / "input_eval.png")
    truth = gt[position]
    masks = [p.numpy().astype(np.uint8) for p in (pred["mlmp"], pred["quality"], truth)]
    for name, mask in zip(("mlmp", "trace", "ground_truth"), masks, strict=True):
        assert mask.shape == (rgb.height, rgb.width)
        Image.fromarray(mask).save(directory / f"{name}.png")
    names = {"mlmp":"MLMP", "quality":"TRACE"}
    counts = {names[arm]: record_counts([p], [truth], len(vocab)) for arm,p in pred.items()}
    root = Path(cfg["data_dir"])
    receipt = dict(
        dataset=title, dataset_key=dataset_name, suite=suite, full_split_images=total,
        episode_index_zero_based=episode, image_index_zero_based=position, episode_batch=batch,
        episode_image_ids=[Path(p).relative_to(root).as_posix() for p in ordered[episode]],
        image_id=source.relative_to(root).as_posix(), original_image_file=original,
        image_mIoU={name:float(mean_iou(c)) for name,c in counts.items()},
        image_counts=counts, metric="Mean IoU over labels with nonzero union, with the evaluation ignore mask",
        label_vocabulary=list(vocab), active_queries=list(queries), order_sha256=ref["order_sha256"],
        dataset_config=ref["dataset_config"], method_config={names[arm]:cell[0]["method_config"] for arm,cell in cells.items()},
        episode_verification={"MLMP":mlmp_audit,"TRACE":trace_audit},
        trace_prediction_source=trace_source, selection=selection,
    )
    evaluate.atomic_json(directory / "case.json", receipt)
    print(dataset_name, receipt["image_id"], len(ordered[episode]), receipt["image_mIoU"], flush=True)
    return rgb, masks, vocab, receipt


def render(examples):
    tile, gap, left, header, rowspace = 224, 12, 146, 44, 46
    width, height = left + 4*tile + 5*gap, header + (tile + rowspace)*len(examples) + 20
    plot = Image.new("RGB", (width,height), "white")
    pen = ImageDraw.Draw(plot)
    bold = ImageFont.truetype(str(FONTS / "NotoSans-Bold.ttf"), 20)
    text = ImageFont.truetype(str(FONTS / "NotoSans-Regular.ttf"), 15)
    for i, label in enumerate(("Input", "MLMP", "TRACE", "Ground Truth")):
        pen.text((left+gap+i*(tile+gap)+tile/2, 23),label,font=bold,anchor="mm",fill="#18202b")
    for i,(rgb,masks,vocab,info) in enumerate(examples):
        y = header+i*(tile+rowspace)
        colors = palette(vocab)
        if vocab[0] != "background":
            colors[0] = (63,162,190)
        if tuple(vocab) == ("background", "landbird", "waterbird"):
            colors[1], colors[2] = (242,165,54), (45,157,189)
        pen.text((9,y+7),info["dataset"],font=text,fill="#18202b")
        for k, view in enumerate((rgb, *(Image.fromarray(colors[m]) for m in masks))):
            plot.paste(view.resize((tile,tile),Image.Resampling.NEAREST),(left+gap+k*(tile+gap),y))
        x = left+gap
        for idx in np.unique(masks[-1]):
            if idx >= len(vocab) or vocab[idx]=="background":
                continue
            width_label = pen.textlength(vocab[idx],font=text)
            if x + 27 + width_label > width-12:
                break
            pen.rectangle((x,y+tile+10,x+15,y+tile+25),fill=tuple(colors[idx]))
            pen.text((x+20,y+tile+7),vocab[idx],font=text,fill="#18202b")
            x += 36 + int(width_label)
    pen.text((left+gap,height-27),"Legends label selected ground-truth classes. Light gray marks ignored pixels.",
             font=text,fill="#4d5661")
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot.save(PLOTS / "mlmp_trace_examples.png")
    plot.save(PLOTS / "mlmp_trace_examples.pdf",resolution=175)


def main():
    torch.set_num_threads(2)
    cache = {row["case"]:row for row in json.loads((CACHED/"provenance.json").read_text())}
    examples = [export(spec, cache) for spec in CASES]
    render(examples)
    receipts = [spec[-1] for spec in examples]
    evaluate.atomic_json(OUT / "provenance.json", receipts)
    with (OUT / "image_miou.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dataset","image_id","episode_index_zero_based","episode_batch","MLMP_mIoU","TRACE_mIoU"))
        for r in receipts:
            writer.writerow((r["dataset"],r["image_id"],r["episode_index_zero_based"],r["episode_batch"],
                             r["image_mIoU"]["MLMP"],r["image_mIoU"]["TRACE"]))


if __name__ == "__main__":
    main()
