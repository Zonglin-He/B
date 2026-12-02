"""An offline audit of candidate entropy gradients against a supervised direction."""

from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import math
import time

import numpy as np
import torch
from torch.func import functional_call, jvp
from torch.nn import functional as F
from torch.utils.data import DataLoader

from batch_composition import blocks, composition_options, evaluate
from budget_views import choose_episodes
from oracle_regions import token_label_counts

OUT = Path(__file__).resolve().parent / "gradient_audit_study"


def supervised_loss(logits, targets, mapping, num_classes):
    if mapping is not None:
        assignment = torch.tensor(mapping, device=logits.device)[None, :, None, None]
        assignment = assignment.expand_as(logits)
        merged = logits.new_full((logits.shape[0], num_classes, *logits.shape[-2:]), -torch.inf)
        logits = merged.scatter_reduce(1, assignment, logits, reduce="amax")
    valid = (targets >= 0) & (targets < num_classes)
    labels = targets[valid]
    scores = logits.permute(0, 2, 3, 1)[valid]
    nll = F.cross_entropy(scores, labels, reduction="none")
    per_class = nll.new_zeros(num_classes).index_add(0, labels, nll)
    counts = torch.bincount(labels, minlength=num_classes)
    present = counts > 0
    return (per_class[present] / counts[present]).mean()


def region_means(entropy, rows):
    return torch.stack([
        entropy[row["batch_idx"]][torch.as_tensor(row["region"], device=entropy.device)].mean()
        for row in rows
    ])


def gradient_scores(model, images, labels, rows, mapping, num_classes, verify=False):
    parameters = tuple((name, value) for name, value in model.model.named_parameters() if value.requires_grad)
    names, primals = zip(*parameters, strict=True)
    supervised = supervised_loss(model.forward_eval_logits(images, interpolate=True), labels, mapping, num_classes)
    direction = torch.autograd.grad(supervised, primals, allow_unused=True, materialize_grads=True)
    length = torch.linalg.vector_norm(torch.cat([part.flatten() for part in direction]))
    if not (torch.isfinite(length) and length > 0):
        raise ValueError("Supervised gradient must be finite and nonzero.")
    direction = tuple((value / length).detach() for value in direction)

    def entropy_at(*ln):
        logits, _, _ = functional_call(
            model.model,
            dict(zip(names, ln, strict=True)),
            (images, model.text_x[:-1], True),
            dict(vision_outputs=model.vision_outputs, interpolate=False, vision_out_type="mean"),
        )
        return model.trace_softmax_entropy(logits.float()).mean(dim=0)

    with torch.no_grad():
        entropy, derivative = jvp(entropy_at, primals, direction)
        region_entropy = region_means(entropy, rows)
        scores = region_means(derivative, rows)
        assert torch.isfinite(scores).all() and torch.isfinite(region_entropy).all()
    check = None
    if verify:
        sample = np.unique(np.linspace(0, len(rows) - 1, num=min(len(rows), 4), dtype=int))
        sampled = [rows[index] for index in sample]
        losses = region_means(entropy_at(*primals), sampled)
        brute = []
        for index, loss in enumerate(losses.unbind()):
            grad = torch.autograd.grad(loss, primals, retain_graph=index + 1 < len(losses),
                                       allow_unused=True, materialize_grads=True)
            brute.append(torch.stack([(g * d).sum() for g, d in zip(grad, direction, strict=True)]).sum())
        expected = torch.stack(brute)
        observed = scores[sample.tolist()]
        torch.testing.assert_close(observed, expected, atol=2e-5, rtol=2e-3)
        check = dict(max_abs_delta=(observed - expected).abs().max().item(), candidates=len(sample))
    return region_entropy.tolist(), scores.tolist(), supervised.item(), length.item(), check


def choose(dataset, data, config, options):
    if dataset == "coco_cd":
        return [row for block in blocks(data, config) for row in composition_options(block)["mixed_both"].tolist()]
    if dataset == "coco_object":
        return choose_episodes(evaluate.episodes_for, "pilot")(options, data, config)
    return evaluate.episodes_for(options, data, config)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("coco_cd", "coco_object", "ade20k"))
    parser.add_argument("--check", action="store_true")
    command = parser.parse_args()
    dataset = command.dataset
    if dataset == "ade20k":
        from ade20k_transfer import configure
        configure()
    options = SimpleNamespace(
        dataset=dataset, batch_size={"coco_cd": 4, "coco_object": 14, "ade20k": None}[dataset],
        split="official", cohort=None, episode_seed=None, sample_episodes=None, smoke=False,
        backbone="ViT-L/14", arm="quality", lr=None, steps=None, max_regions=None,
    )
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    evaluate.set_global_seed(0)
    cfg, ds, vocab, classes, roles, mapping, _ = evaluate.setup_data(options)
    episodes = choose(dataset, ds, cfg, options)
    if command.check:
        episodes = episodes[:1]
    native, parameters = evaluate.build_model(options, cfg, classes, roles)
    replica, _ = evaluate.build_model(options, cfg, classes, roles)
    replica.model.float()
    replica.text_x = replica.text_x.float()
    candidates_cfg = dict(parameters, adaptation_in_audit=False, direction="macro_class_pixel_NLL",
                          gradient_precision="float32", view_precision="checkpoint_native")
    canonical = mapping or tuple(range(len(vocab)))
    paths = [[str(ds.samples[index][0]) for index in episode] for episode in episodes]
    protocol = dict(dataset=dataset, configuration=cfg, candidate_config=candidates_cfg, classes=vocab,
                    order_sha256=hashlib.sha256(json.dumps(paths).encode()).hexdigest(),
                    images=sum(map(len, paths)), episodes=len(paths), check_only=command.check)
    dest = OUT / (dataset + ("_check" if command.check else ""))
    dest.mkdir(parents=True, exist_ok=True)
    evaluate.atomic_json(dest / "protocol.json", protocol)
    stream_tmp = dest / "episodes.part"
    batches = DataLoader(ds, batch_sampler=episodes, collate_fn=evaluate.trace_collate,
                         num_workers=2, pin_memory=True)
    start = time.monotonic()
    with stream_tmp.open("w") as output:
        for idx, (batch, expected) in enumerate(zip(batches, paths, strict=True)):
            assert batch["meta"]["img_path"] == expected
            x = batch["img_patches"].cuda(non_blocking=True)
            targets = torch.cat(batch["gt"]).to(x.device)
            assert x.shape[0] == targets.shape[0] and targets.shape[-2:] == x.shape[-2:]
            valid = evaluate.build_patch_valid_mask(batch["meta"], cfg["patch_size"], cfg["patch_stride"], x.device)
            ids = evaluate.build_patch_image_ids(batch["meta"], x.device)
            native.estimate_trace_reliability(x, valid_mask=valid, image_ids=ids)
            rows = native.last_candidate_stats
            assert len(rows) and all(row["batch_idx"] == row["image_idx"] for row in rows)
            entropy, scores, supervised, norm, check = gradient_scores(
                replica, x, targets, rows, mapping, len(vocab), verify=idx == 0)
            label_counts = [token_label_counts(y.squeeze(0).numpy(), rows[0]["region"].shape, len(vocab))
                            for y in batch["gt"]]
            records = []
            for row, ent, score in zip(rows, entropy, scores, strict=True):
                label = canonical[row["class_idx"]]
                inside = label_counts[row["batch_idx"]][row["region"]].sum(axis=0)
                valid_pixels = int(inside.sum())
                records.append(dict(label=label, patch=row["batch_idx"], confidence=row["confidence"],
                                    q=row["reliability"], area=row["area"], entropy=ent, utility=score,
                                    purity=(float(inside[label]) / valid_pixels if valid_pixels else None)))
            assert math.isfinite(supervised) and math.isfinite(norm)
            signatures = [(row["batch_idx"], row["class_idx"], row["component_idx"], row["area"])
                          for row in rows]
            entry = dict(images=expected, regions=records, supervised_nll=supervised,
                         supervised_grad_norm=norm, checked_direct=check,
                         candidate_sha256=hashlib.sha256(repr(signatures).encode()).hexdigest())
            print(json.dumps(entry, allow_nan=False), file=output, flush=True)
            if idx % 10 == 0:
                print(dataset, idx + 1, len(episodes), round(time.monotonic() - start, 1), check, flush=True)
    stream_tmp.replace(dest / "episodes.jsonl")
    print("Completed", dataset, len(episodes), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
