"""Replay original paired episodes and export actual final segmentation masks."""

from argparse import Namespace
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from candidate_separation import HERE, SOURCE, SUITES, evaluate, load_cell, recorded
from summarize import mean_iou
from trace_ovss.cli import build_patch_image_ids, build_patch_valid_mask, set_global_seed
from trace_ovss.data.datasets import CLIP_MEAN, CLIP_STD, trace_collate
from trace_ovss.evaluation import SegmentationMetrics

DEST = HERE / "segmentation_examples"
FONTS = Path("/usr/share/fonts/truetype/noto")
ARMS = ("confidence", "quality")
TITLE = {"coco_object":"COCO Object", "coco_cd":"COCO-CD"}


def representative(values, condition):
    """Choose the middle nonzero effect of the requested sign."""
    indices = np.flatnonzero(condition)
    sorted_indices = indices[np.argsort(values[indices], kind="stable")]
    return int(sorted_indices[len(sorted_indices)//2])


def pick_episodes(cells):
    a, b = (cells[arm] for arm in ARMS)
    assert a[0]["order_sha256"] == b[0]["order_sha256"]
    assert all(x["images"] == y["images"] for x, y in zip(a[2], b[2], strict=True))
    delta = mean_iou(b[3]) - mean_iou(a[3])
    return [(representative(delta, condition), bool(positive))
            for condition, positive in ((delta > 0, True), (delta < 0, False))
            if condition.any()]


def image_scores(predictions, targets):
    scores = []
    for confidence, trace, truth in zip(*predictions, targets, strict=True):
        keep = (truth > 0) & (truth < 255)
        labels, counts = np.unique(truth[keep], return_counts=True)
        labels = labels[counts >= 100]
        if not len(labels):
            scores.append(None)
            continue
        arms = {}
        for name, pred in zip(ARMS, (confidence, trace), strict=True):
            valid = truth != 255
            iou = [np.count_nonzero((pred == label) & (truth == label) & valid) /
                   np.count_nonzero(((pred == label) | (truth == label)) & valid)
                   for label in labels]
            arms[name] = 100 * float(np.mean(iou))
        scores.append(arms)
    return scores


def select_image(scores, improve):
    effects = np.array([s["quality"] - s["confidence"] if s else np.nan for s in scores])
    agrees = effects > 0 if improve else effects < 0
    if agrees.any():
        return representative(effects, agrees)
    finite = np.flatnonzero(np.isfinite(effects))
    assert len(finite)
    return int(finite[np.argmin(np.abs(effects[finite]))])


def replay(ds):
    name, reference = recorded(ds)
    cells = {arm: load_cell(SOURCE / name / arm / "result.json") for arm in ARMS}
    selected = pick_episodes(cells)
    args = Namespace(dataset=ds, split=reference["split"], cohort=None,
                     batch_size=reference["dataset_config"]["batch_size"],
                     backbone=reference["backbone"], lr=None, steps=None, max_regions=None,
                     episode_seed=reference["episode_seed"], sample_episodes=None, smoke=False)
    cfg, dataset, vocab, classes, roles, mapping, _ = evaluate.setup_data(args)
    assert list(vocab) == reference["vocabulary"] and list(classes) == reference["queries"]
    assert json.loads(json.dumps(cfg, default=str)) == reference["dataset_config"]
    episodes = evaluate.episodes_for(args, dataset, cfg)
    paths = [[str(dataset.samples[i][0]) for i in episode] for episode in episodes]
    assert hashlib.sha256(json.dumps(paths).encode()).hexdigest() == reference["order_sha256"]
    batches = [trace_collate([dataset[j] for j in episodes[episode]]) for episode, _ in selected]
    outputs = {}
    for arm in ARMS:
        args.arm = arm
        model, params = evaluate.build_model(args, cfg, classes, roles)
        assert json.loads(json.dumps(params)) == cells[arm][0]["method_config"]
        outputs[arm] = []
        for (episode, _), data in zip(selected, batches, strict=True):
            assert paths[episode] == data["meta"]["img_path"]
            inputs = data["img_patches"].cuda()
            assert len(inputs) == len(paths[episode])
            if cells[arm][0]["transitions"]:
                model.reset()
                list(evaluate.predictions(model.evaluate(inputs), data, cfg, mapping))
            valid = build_patch_valid_mask(data["meta"], cfg["patch_size"], cfg["patch_stride"], inputs.device)
            ids = build_patch_image_ids(data["meta"], inputs.device)
            losses = model.adapt(inputs, valid_mask=valid, image_ids=ids)
            assert len(losses) == reference["method_config"]["steps"]
            preds = list(evaluate.predictions(model.evaluate(inputs), data, cfg, mapping))
            meter = SegmentationMetrics(len(vocab))
            for pred, actual in zip(preds, data["gt"], strict=True):
                meter.update(pred, actual[0])
            observed = cells[arm][2][episode]
            assert evaluate.tensor_counts(meter) == observed["counts"], (ds, arm, episode)
            outputs[arm].append([p.numpy() for p in preds])
        del model
        torch.cuda.empty_cache()

    cases = []
    for i, ((episode, improve), data) in enumerate(zip(selected, batches, strict=True)):
        target = [y[0].numpy() for y in data["gt"]]
        preds = [outputs[arm][i] for arm in ARMS]
        scores = image_scores(preds, target)
        chosen = select_image(scores, improve)
        source = Path(paths[episode][chosen])
        shown = data["img_patches"][chosen] * CLIP_STD + CLIP_MEAN
        rgb = Image.fromarray(shown.permute(1, 2, 0).round().clamp(0, 255).byte().numpy())
        masks = [p[chosen] for p in preds] + [target[chosen]]
        case_id = f"{ds}_{'gain' if improve else 'loss'}"
        folder = DEST / case_id
        folder.mkdir(parents=True, exist_ok=True)
        rgb.save(folder / "input.png")
        for title, mask in zip(("confidence", "trace", "gt"), masks, strict=True):
            Image.fromarray(mask.astype(np.uint8)).save(folder / f"{title}.png")
        point = float(mean_iou(cells["quality"][3][episode]) - mean_iou(cells["confidence"][3][episode]))
        provenance = dict(case=case_id, dataset=ds, image_name=source.name, episode_index=episode,
                          episode_images=[Path(x).name for x in paths[episode]],
                          order_sha256=reference["order_sha256"], episode_trace_minus_confidence=point,
                          image_gt_present_foreground_iou=scores[chosen],
                          checks="exact per-class intersection and union match on full episodes for both arms")
        cases.append((rgb, masks, vocab, provenance))
    return cases


def palette(vocab):
    colors = np.empty((256, 3), dtype=np.uint8)
    for i in range(256):
        j = i
        values = [0,0,0]
        for bit in range(8):
            for channel in range(3):
                values[channel] |= ((j >> channel) & 1) << (7-bit)
            j >>= 3
        colors[i] = values
    if tuple(vocab) == ("background", "cat", "dog"):
        colors[1], colors[2] = (242, 165, 54), (45, 157, 189)
    colors[0] = (32, 37, 44)
    colors[255] = (199, 204, 212)
    return colors


def render(cases):
    tile, gap, left, header, rowspace, legendheight = 224, 12, 130, 45, 68, 50
    width = left + 4*tile + 5*gap
    height = header + (tile + rowspace)*len(cases) + legendheight
    plot = Image.new("RGB", (width,height), "white")
    pen = ImageDraw.Draw(plot)
    title_font = ImageFont.truetype(str(FONTS / "NotoSans-Bold.ttf"), 21)
    note_font = ImageFont.truetype(str(FONTS / "NotoSans-Regular.ttf"), 16)
    for i, heading in enumerate(("Input", "Confidence weighting", "TRACE", "GT")):
        pen.text((left+gap+i*(tile+gap)+tile/2, 25),heading,font=title_font,anchor="mm",fill="#18202b")
    for i, (rgb, masks, vocab, info) in enumerate(cases):
        y = header+i*(tile+rowspace)
        colors = palette(vocab)
        pen.text((10,y+12),TITLE[info["dataset"]],font=note_font,fill="#18202b")
        sign = "gain" if info["episode_trace_minus_confidence"]>0 else "loss"
        pen.text((10,y+37),f"Episode {sign}",font=note_font,fill="#4d5661")
        views = [rgb]+[Image.fromarray(colors[m.astype(np.uint8)]) for m in masks]
        for k, view in enumerate(views):
            x = left+gap+k*(tile+gap)
            plot.paste(view.resize((tile,tile), Image.Resampling.NEAREST), (x,y))
        x = left+gap
        labels = [int(k) for k in np.unique(masks[-1]) if int(k) < len(vocab) and k != 0]
        for label in labels:
            text = vocab[label]
            if x + 30 + pen.textlength(text,font=note_font) > width-12:
                break
            pen.rectangle((x,y+tile+12,x+18,y+tile+30), fill=tuple(colors[label]))
            pen.text((x+23,y+tile+9),text,font=note_font,fill="#18202b")
            x += int(pen.textlength(text,font=note_font)) + 42
    pen.text((left+gap,height-40),"Dark gray: background. Light gray: ignored ground-truth pixels.",
             font=note_font,fill="#4d5661")
    stem = HERE / "figures/segmentation_examples"
    plot.save(stem.with_suffix(".png"))
    plot.save(stem.with_suffix(".pdf"),resolution=175)
    evaluate.atomic_json(DEST / "provenance.json", [x[-1] for x in cases])


if __name__ == "__main__":
    torch.set_num_threads(2)
    set_global_seed(0)
    render([example for name in SUITES for example in replay(name)])
