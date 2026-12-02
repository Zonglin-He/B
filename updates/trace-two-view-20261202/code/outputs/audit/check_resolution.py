"""Measure resized-grid versus native-grid scoring for the same VOC20 logits."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from trace_ovss.cli import collapse_class_extensions, set_global_seed
from trace_ovss.configs import best_config
from trace_ovss.data import prepare_data
from trace_ovss.data.roles import class_roles_for, extend_class_roles
from trace_ovss.evaluation import SegmentationMetrics
from trace_ovss.method.trace import TRACE

out = Path(__file__).parent
torch.set_num_threads(2)
set_global_seed(0)
cfg = best_config("voc20", "data")
loader, vocab = prepare_data(cfg, workers=0)
roles = extend_class_roles(class_roles_for(cfg["dataset"],vocab.classes), vocab.extension_to_class)
method = TRACE(classes=vocab.extensions, class_roles=roles, device="cuda", **{
    k:cfg[k] for k in ("lr","steps","trace_max_regions","trace_view_batch_size")})
meta, *rows = map(json.loads,(out / "voc20_117.jsonl").read_text().splitlines())
metrics = {v:{k:SegmentationMetrics(len(vocab.classes)) for k in ("resized","native")}
           for v in ("frozen","full")}
for row in rows:
    sample = loader.dataset[row["batch_index"]]
    x = sample["img_patches"].cuda()
    with Image.open(sample["meta"]["seg_map_path"]) as img:
        truth = torch.from_numpy(loader.dataset._prepare_labels(np.asarray(img)))
    for variant in metrics:
        if variant == "frozen":
            method.reset()
        else:
            method.adapt(x)
        logits = method.evaluate(x)
        native = F.interpolate(logits, size=truth.shape, mode="bilinear", align_corners=False)
        for key, grid, gt in (("resized",logits,sample["gt"][0]), ("native",native,truth)):
            scores = collapse_class_extensions(grid[0].softmax(0), vocab.extension_to_class)
            metrics[variant][key].update(scores.argmax(0),gt)
for variant in metrics:
    ref = sum(np.array(r["results"][variant]["intersection"]) for r in rows)
    assert np.array_equal(ref, metrics[variant]["resized"].intersection.numpy())
result = {v:{k:m.compute() for k,m in sub.items()} for v,sub in metrics.items()}
(out/"resolution.json").write_text(json.dumps(result,indent=2)+"\n")
print(result)
