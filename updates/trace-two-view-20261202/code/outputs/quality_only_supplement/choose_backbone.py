"""Pick a ViT-B/16 run using only its designated calibration cohort."""
from pathlib import Path
import json
import sys

out = Path(__file__).resolve().parent
dataset, arm = sys.argv[1:]
candidates = []
for slot in range(4):
    p = out / f"tune_{dataset}_{slot}" / arm
    result = json.loads((p/"result.json").read_text())
    protocol = json.loads((p/"protocol.json").read_text())
    assert protocol["cohort"] in {"voc_train_calibration", "cd_calibration"}
    assert protocol["dataset"] == dataset and protocol["arm"] == arm
    method = protocol["method_config"]
    candidates.append(dict(slot=slot, mIoU=result["mIoU"], images=result["images"],
                           order_sha256=protocol["order_sha256"], lr=method["lr"], steps=method["steps"]))
assert len({r["order_sha256"] for r in candidates}) == 1
chosen = max(candidates,key=lambda r:(r["mIoU"],-r["slot"]))
dest = out/"backbone_calibration"
dest.mkdir(exist_ok=True)
(dest/f"{dataset}_{arm}.json").write_text(json.dumps(dict(dataset=dataset,arm=arm,trials=candidates,selected=chosen),
                                                       indent=2)+"\n")
print(chosen["lr"], chosen["steps"])
