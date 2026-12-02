"""Attribute timed packed TRACE probe work on the locked training cohort."""

from pathlib import Path
from types import SimpleNamespace
import json
from time import perf_counter

import torch

import budget_views as packed
from prepare_coco_budget_data import TARGET
from train_budget import CalibratedTRACE, RUNS, cell_by_name

evaluate = packed.evaluate
OUT = Path(__file__).resolve().parent
EPISODES = (0, 5, 10, 15, 20, 25, 30, 35)


def group_events(begin, end):
    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)
    first.record()
    begin.append(first)
    end.append(last)
    return last


def main():
    locked = json.loads((RUNS / "selection.json").read_text())["chosen"]["trace"]
    _, steps, lr, k, allocation = cell_by_name(locked)
    args = SimpleNamespace(dataset="coco_object", split="official", batch_size=14, cohort=None,
                           backbone="ViT-L/14", arm="quality", steps=steps, lr=lr, max_regions=k)
    torch.set_num_threads(2)
    evaluate.set_global_seed(0)
    cfg, dataset, _, classes, roles, mapping, _ = evaluate.setup_data(args)
    manifest = json.loads((TARGET / "manifest.json").read_text())
    dataset.samples = [(TARGET / "images/train2017" / row["image"],
                        TARGET / "annotations/train2017" / row["mask"]) for row in manifest["pairs"]]
    assert len(dataset) == 560
    batches = evaluate.DataLoader(dataset, num_workers=2, collate_fn=evaluate.trace_collate, pin_memory=True,
                                  batch_sampler=[list(range(i * 14, (i + 1) * 14)) for i in EPISODES])
    packed.assignment = "shared"
    evaluate.ControlledTRACE = CalibratedTRACE
    model, _ = evaluate.build_model(args, cfg, classes, roles)
    model.class_weighting = allocation
    model.canonical = mapping

    raw_probes = model._forward_trace_view_batches
    raw_head = model.forward_eval_logits
    raw_encode = model.model.encode_dense_layers
    on_probe = False
    starts = {"evaluation": [], "encode": []}
    ends = {"evaluation": [], "encode": []}

    def probes(*args, **kwargs):
        nonlocal on_probe
        on_probe = True
        try:
            return raw_probes(*args, **kwargs)
        finally:
            on_probe = False

    def timed(name, function):
        def call(*args, **kwargs):
            if not on_probe:
                return function(*args, **kwargs)
            last = group_events(starts[name], ends[name])
            result = function(*args, **kwargs)
            last.record()
            return result
        return call

    model._forward_trace_view_batches = probes
    model.forward_eval_logits = timed("evaluation", raw_head)
    model.model.encode_dense_layers = timed("encode", raw_encode)
    samples = []
    for index, batch in zip(EPISODES, batches, strict=True):
        x = batch["img_patches"].cuda(non_blocking=True)
        valid = evaluate.build_patch_valid_mask(batch["meta"], cfg["patch_size"], cfg["patch_stride"], x.device)
        ids = evaluate.build_patch_image_ids(batch["meta"], x.device)
        torch.cuda.synchronize()
        start = perf_counter()
        losses = model.adapt(x, valid_mask=valid, image_ids=ids)
        evaluate_predictions = list(evaluate.predictions(model.evaluate(x), batch, cfg, mapping))
        torch.cuda.synchronize()
        assert len(losses) == steps and len(evaluate_predictions) == len(x)
        times = {key: sum(a.elapsed_time(b) for a, b in zip(starts[key], ends[key], strict=True))
                 for key in starts}
        assert len(starts["evaluation"]) == len(starts["encode"]) > 0
        samples.append(dict(episode=index, images=len(x), probes=model.last_probe_views,
                            elapsed_ms=1000 * (perf_counter() - start),
                            probe_forward_ms=times["evaluation"], probe_encoder_ms=times["encode"],
                            probe_head_ms=times["evaluation"] - times["encode"]))
        for timer in (*starts.values(), *ends.values()):
            timer.clear()
    measured = samples[2:]
    images = sum(row["images"] for row in measured)
    totals = {key: sum(row[key] for row in measured) / images
              for key in ("elapsed_ms", "probe_forward_ms", "probe_encoder_ms", "probe_head_ms")}
    evaluate.atomic_json(OUT / "train_budget_profile.json", dict(setting=locked, episodes=samples, per_image_ms=totals))
    print("Probe timings per training image", totals)


if __name__ == "__main__":
    main()
