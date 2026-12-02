"""Compare batch construction on fixed sixteen-image COCO-CD blocks."""

from pathlib import Path
import json
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "quality_only_supplement"))
import evaluate

SEED = 309277


def composition_options(grid):
    """Grid axes are foreground class, scene attribute, and sample."""
    return {
        "homogeneous": grid.reshape(4, 4),
        "mixed_class": grid.transpose(1, 2, 0).reshape(4, 4),
        "mixed_scene": grid.transpose(0, 2, 1).reshape(4, 4),
        "mixed_both": grid.reshape(4, 4).T,
        "large_mixed": grid.reshape(1, 16),
    }


def blocks(dataset, config):
    root = Path(config["data_dir"])
    release = root / "annotations" / "instances_test_balanced.json"
    groups = {str(root / "images" / row["file_name"]): row["group_id"]
              for row in json.loads(release.read_text())["images"]}
    rng = np.random.default_rng(SEED)
    sample_groups = []
    for group in range(4):
        ids = [index for index, (path, _) in enumerate(dataset.samples) if groups[str(path)] == group]
        assert len(ids) == 125
        sample_groups.append(rng.permutation(ids)[:124].reshape(31, 4))
    matrices = np.stack(sample_groups, axis=1).reshape(31, 2, 2, 4)
    assert len(np.unique(matrices)) == 496
    return matrices


if __name__ == "__main__":
    composition = sys.argv.pop(1)
    args = evaluate.parse_args()
    assert args.dataset == "coco_cd" and args.arm in {"quality", "mlmp", "frozen"}
    assert not args.smoke and args.sample_episodes is None and args.episode_seed is None
    assert args.batch_size == (16 if composition == "large_mixed" else 4)

    def episodes_for(args, dataset, cfg):
        return [row for block in blocks(dataset, cfg)
                for row in composition_options(block)[composition].tolist()]

    original = evaluate.build_model

    def build(args, cfg, classes, roles):
        model, params = original(args, cfg, classes, roles)
        return model, dict(params, composition=composition, composition_seed=SEED, paired_block_size=16)

    evaluate.episodes_for = episodes_for
    evaluate.build_model = build
    evaluate.OUT = OUT / "composition_study"
    evaluate.run(args)
