"""Isolate readout and reduction effects on repeated low-precision Adam updates."""

import json
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

import budget_views as packed

evaluate = packed.evaluate


def initial_gradient(model):
    return torch.cat([parameter.grad.detach().float().flatten()
                      for group in model.optimizer.param_groups for parameter in group["params"]
                      if parameter.grad is not None]).cpu()


def updates(model, images, original, region_stats, mapping, dense):
    model.reset()
    grid = region_stats[0]["region"].shape
    weights = packed.packed_weights(region_stats, (len(images), *grid), images.device)
    losses = []
    for step in range(model.steps):
        logits = torch.nan_to_num(model.forward_adapt_logits(images).float(), nan=0.0,
                                  neginf=-1e4, posinf=1e4)
        entropy = torch.nan_to_num(model.trace_softmax_entropy(logits), nan=0.0,
                                   neginf=0.0, posinf=0.0)
        loss = (packed.packed_loss(entropy, weights) if dense else
                model.trace_region_normalized_entropy(entropy, original))
        loss.backward()
        if step == 0:
            gradient = initial_gradient(model)
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        losses.append(loss.detach().item())
    probability = model.evaluate(images).float().softmax(1)
    semantic = torch.stack([evaluate.collapse_class_extensions(p, mapping).argmax(0) for p in probability])
    return probability.argmax(1).cpu(), semantic.cpu(), gradient, losses


def stats(model, images, valid, ids):
    model.reset()
    terms = model.estimate_trace_reliability(images, valid, ids)["region_terms"]
    return terms, model.last_candidate_stats


def main():
    args = SimpleNamespace(dataset="coco_object", batch_size=14, split="official", cohort=None,
                           episode_seed=None, sample_episodes=None, smoke=False, arm="quality",
                           backbone="ViT-L/14", lr=0.003, steps=4, max_regions=8)
    cfg, dataset, _, classes, roles, mapping, _ = evaluate.setup_data(args)
    pilot = packed.choose_episodes(evaluate.episodes_for, "pilot")(args, dataset, cfg)
    batches = DataLoader(dataset, batch_sampler=[pilot[i] for i in (0, 6, 15)], num_workers=2,
                         collate_fn=evaluate.trace_collate)
    packed.assignment = packed.shared_views.MODE = "shared"
    evaluate.ControlledTRACE = packed.SharedViewsTRACE
    original, _ = evaluate.build_model(args, cfg, classes, roles)
    evaluate.ControlledTRACE = packed.PackedTRACE
    vectorized, _ = evaluate.build_model(args, cfg, classes, roles)

    comparisons = []
    for batch in batches:
        x = batch["img_patches"].cuda()
        valid = evaluate.build_patch_valid_mask(batch["meta"], cfg["patch_size"],
                                                cfg["patch_stride"], x.device)
        ids = evaluate.build_patch_image_ids(batch["meta"], x.device)
        native_tensors, native_rows = stats(original, x, valid, ids)
        packed_tensors, packed_rows = stats(vectorized, x, valid, ids)
        labels, semantic, first, losses = updates(original, x, native_tensors, native_rows, mapping, dense=False)
        for name, tensors, rows, dense in (
            ("repeat original", native_tensors, native_rows, False),
            ("packed readout only", packed_tensors, packed_rows, False),
            ("dense reduction only", native_tensors, native_rows, True),
            ("packed readout and dense reduction", packed_tensors, packed_rows, True),
        ):
            changed, changed_semantic, gradient, candidate_losses = updates(
                original, x, tensors, rows, mapping, dense=dense)
            delta = gradient - first
            comparisons.append(dict(
                variant=name, first_image=batch["meta"]["img_path"][0],
                visual_parameter_dtype=str(original.optimizer.param_groups[0]["params"][0].dtype),
                relative_initial_gradient_error=(delta.norm() / first.norm()).item(),
                initial_gradient_sign_changes=int((torch.sign(first) != torch.sign(gradient)).sum()),
                loss_differences=np.subtract(candidate_losses, losses).tolist(),
                query_disagreement_pct=100 * (labels != changed).float().mean().item(),
                semantic_disagreement_pct=100 * (semantic != changed_semantic).float().mean().item(),
            ))
    (packed.OUT / "latency_study" / "roundoff_probe.json").write_text(
        json.dumps(comparisons, indent=2) + "\n")
    print(f"Recorded {len(comparisons)} floating-point update comparisons.")


if __name__ == "__main__":
    main()
