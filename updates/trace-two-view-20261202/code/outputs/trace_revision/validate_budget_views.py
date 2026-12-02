"""Check the accelerated implementation against the original on real batches."""

from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

import budget_views as packed

evaluate = packed.evaluate


def signatures(rows):
    return [
        (row["batch_idx"], row["image_idx"], row["class_idx"],
         row["component_idx"], row["area"], row["region"].tobytes())
        for row in rows
    ]


def entropy(model, images):
    return model.trace_softmax_entropy(model.forward_adapt_logits(images).float())


def check_one(reference, candidate, images, valid, ids):
    stats = []
    for model in (reference, candidate):
        model.reset()
        result = model.estimate_trace_reliability(images, valid, ids)
        stats.append((result["region_terms"], model.last_candidate_stats))
    terms, before = stats[0]
    _, after = stats[1]
    assert signatures(before) == signatures(after)
    old = [row["reliability"] for row in before]
    new = [row["reliability"] for row in after]
    score_delta = float(np.max(np.abs(np.subtract(old, new))))
    assert score_delta < 2e-5

    reference_entropy = entropy(reference, images).detach().requires_grad_(True)
    fast_entropy = reference_entropy.detach().clone().requires_grad_(True)
    old_loss = reference.trace_region_normalized_entropy(reference_entropy, terms)
    weights = packed.packed_weights(after, fast_entropy.shape[-3:], images.device)
    new_loss = packed.packed_loss(fast_entropy, weights)
    old_loss.backward()
    new_loss.backward()
    torch.testing.assert_close(old_loss, new_loss, rtol=1e-5, atol=1e-6)
    gradient_delta = (reference_entropy.grad - fast_entropy.grad).abs().max().item()
    torch.testing.assert_close(reference_entropy.grad, fast_entropy.grad, rtol=2e-5, atol=1e-7)

    reference_loss = reference.adapt(images, valid, ids)
    new_losses = candidate.adapt(images, valid, ids)
    with torch.no_grad():
        old_labels = reference.evaluate(images).argmax(dim=1)
        new_labels = candidate.evaluate(images).argmax(dim=1)
    discordance = (old_labels != new_labels).float().mean().item()
    return dict(candidates=len(before), views=candidate.last_probe_views,
                max_abs_q_delta=score_delta, max_abs_entropy_grad_delta=gradient_delta,
                loss_differences=np.subtract(new_losses, reference_loss).tolist(),
                output_grid_disagreement_pct=100 * discordance)


def main():
    args = SimpleNamespace(dataset="coco_object", batch_size=14, split="official", cohort=None,
                           episode_seed=None, sample_episodes=None, smoke=False, arm="quality",
                           backbone="ViT-L/14", lr=0.003, steps=4, max_regions=8)
    cfg, ds, _, classes, roles, _, _ = evaluate.setup_data(args)
    episodes = packed.choose_episodes(evaluate.episodes_for, "pilot")(args, ds, cfg)
    batches = DataLoader(ds, batch_sampler=[episodes[i] for i in (0, 6, 15)],
                         collate_fn=evaluate.trace_collate, num_workers=2)
    evaluate.ControlledTRACE = packed.SharedViewsTRACE
    reference, _ = evaluate.build_model(args, cfg, classes, roles)
    evaluate.ControlledTRACE = packed.PackedTRACE
    candidate, _ = evaluate.build_model(args, cfg, classes, roles)
    profile = {name: packed.shape_profile(model)
               for name, model in (("reference", reference), ("packed", candidate))}

    rows = []
    for mode in ("exact", "shared"):
        packed.assignment = packed.shared_views.MODE = mode
        for batch in batches:
            images = batch["img_patches"].cuda()
            valid = evaluate.build_patch_valid_mask(
                batch["meta"], cfg["patch_size"], cfg["patch_stride"], images.device)
            ids = evaluate.build_patch_image_ids(batch["meta"], images.device)
            for stages in profile.values():
                stages.clear()
            record = check_one(reference, candidate, images, valid, ids)
            assert reference.last_probe_views == record["views"]
            timing = {
                name: dict(reset_ms=1000 * stages["reset"][-1],
                           candidate_ms=1000 * stages["collect_trace_candidates"][-1],
                           views_ms=1000 * stages["evaluate_trace_views"][-1],
                           reliability_ms=1000 * stages["estimate_trace_reliability"][-1],
                           update_forwards_ms=1000 * sum(stages["forward_adapt_logits"][-4:]),
                           total_adapt_ms=1000 * stages["adapt"][-1])
                for name, stages in profile.items()
            }
            rows.append(dict(mode=mode, images=batch["meta"]["img_path"], timing=timing, **record))

    destination = Path(__file__).resolve().parent / "latency_study" / "parity.json"
    destination.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Verified both assignments on {len(rows)} real batch comparisons.")


if __name__ == "__main__":
    main()
