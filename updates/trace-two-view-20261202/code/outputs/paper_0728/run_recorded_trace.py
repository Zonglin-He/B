"""Run the frozen CLI and record image counts and class statistics at each trial."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch

out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path.insert(0, str(out / "source"))
from trace_ovss import cli

assert Path(cli.__file__).resolve().is_relative_to(out / "source")
args = cli.build_parser().parse_args()
specs = json.loads((out / "environment_and_data.json").read_text())["datasets"]
expected = specs[args.dataset]["count"]
seed = args.seed
NativeMetrics = cli.SegmentationMetrics


def write_scores(path, values, metric):
    tmp = path.with_suffix(".part")
    record = dict(seed=seed, images=expected, **values,
                  intersection=metric.intersection.long().tolist(),
                  union=metric.union.long().tolist())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(record, indent=2)+"\n")
    tmp.replace(path)


class RecordedMetrics(NativeMetrics):
    def __init__(self, *params, **kwargs):
        super().__init__(*params, **kwargs)
        self.images = 0
        self.other = None
        if args.dataset == "coco_object" and args.data_dir:
            config = cli.resolved_config(args)
            dataset = cli.prepare_data(config, workers=0)[0].dataset
            self.other_paths = [
                root / "data/coco_stuff/annotations/val2017" / mask.name
                for image, mask in dataset.samples
            ]
            assert len(self.other_paths) == expected and all(p.exists() for p in self.other_paths)
            self.other = NativeMetrics(*params, **kwargs)

    def update(self, prediction, target):
        super().update(prediction, target)
        if self.other is not None:
            height, width = target.shape
            with Image.open(self.other_paths[self.images]) as mask:
                labels = np.array(mask.resize((width, height), Image.Resampling.NEAREST))
            self.other.update(prediction, torch.from_numpy(labels).long())
        self.images += 1

    def compute(self):
        global seed
        assert self.images == expected, (self.images, expected)
        values = super().compute()
        write_scores(args.output / args.dataset / f"seed{seed}.json", values, self)
        if self.other is not None:
            path = out / "alternative_masks" / args.dataset / f"seed{seed}.json"
            write_scores(path, self.other.compute(), self.other)
        seed += 1
        return values


cli.SegmentationMetrics = RecordedMetrics
result = cli.run(args)
assert [r["seed"] for r in result["trials"]] == list(range(args.seed, args.seed+args.trials))
