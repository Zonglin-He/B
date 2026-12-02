"""Compare full-state and trainable-only resets on identical VOC20 episodes."""
import json
import statistics
import time
from pathlib import Path

import torch
from trace_ovss.cli import set_global_seed
from trace_ovss.configs import best_config
from trace_ovss.data import prepare_data
from trace_ovss.data.roles import class_roles_for, extend_class_roles
from trace_ovss.method.trace import TRACE

torch.set_num_threads(2)
set_global_seed(0)
cfg = best_config("voc20", "data")
loader, vocab = prepare_data(cfg, workers=0)
roles = extend_class_roles(class_roles_for(cfg["dataset"], vocab.classes), vocab.extension_to_class)
method = TRACE(classes=vocab.extensions, class_roles=roles, device="cuda", **{
    k:cfg[k] for k in ("lr","steps","trace_max_regions","trace_view_batch_size")})
params = [p for p in method.model.parameters() if p.requires_grad]
snapshot = [p.detach().clone() for p in params]
original_reset = method.reset

@torch.no_grad()
def small_reset():
    for p, saved in zip(params, snapshot):
        p.copy_(saved)
    method.optimizer.load_state_dict(method.optimizer_state)

def measure(f):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(25):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / 25

times = {"full":[], "small":[]}
checks = []
for i in range(6):
    names = ("full","small") if i % 2 == 0 else ("small","full")
    data = loader.dataset[i]["img_patches"].cuda()
    outputs = {}
    for name in names:
        method.reset = original_reset if name == "full" else small_reset
        times[name].append(measure(method.reset))
        losses = method.adapt(data)
        outputs[name] = (losses, method.evaluate(data).detach().cpu())
    a,b = outputs["full"],outputs["small"]
    checks.append({"image":str(loader.dataset.samples[i][0].name),
                   "max_logit_error":(a[1]-b[1]).abs().max().item(),
                   "equal_loss_trajectory":a[0]==b[0],
                   "changed_pixels":(a[1].argmax(1)!=b[1].argmax(1)).sum().item()})

result = {"full_bytes":sum(v.numel()*v.element_size() for v in method.model_state.values()),
          "trainable_bytes":sum(v.numel()*v.element_size() for v in snapshot),
          "ms_per_reset_median":{k:statistics.median(v) for k,v in times.items()},
          "ms_per_reset_runs":times,"checks":checks}
out = Path(__file__).with_name("reset.json")
out.write_text(json.dumps(result,indent=2)+"\n")
print(result, flush=True)
