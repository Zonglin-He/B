"""Verify image-level edit matching and paired location contrasts."""

from pathlib import Path
import csv
import json
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "quality_only_supplement"))
from analyze import DRAWS, load_cell
from summarize import mean_iou


def bootstrap(counts, draws):
    pooled = draws @ counts.reshape(len(counts), -1)
    return mean_iou(pooled.reshape(len(draws), *counts.shape[1:]))


def main():
    rows = []
    for dataset, count in (("coco_cd", 500), ("coco_object", 504)):
        audits, cells = {}, {}
        reference = None
        for tag, folder in (("area", "context_study"), ("area_rgb_rms", "context_energy_study")):
            for side in ("near", "far"):
                path = OUT / folder / f"{dataset}_{side}/quality"
                record = load_cell(path / "result.json")
                protocol, values, episodes, _ = record
                settings = protocol["method_config"]
                assert protocol["dataset"] == dataset and values["images"] == count
                assert settings["context_edit"] == side and settings["fraction_of_outside_tokens_edited"] == .5
                signature = ([e["candidate_sha256"] for e in episodes],
                             [e["images"] for e in episodes], protocol["queries"],
                             protocol["order_sha256"], protocol["dataset_config"],
                             {key: value for key, value in settings.items()
                              if key not in {"context_edit", "matching", "magnitude"}})
                if reference is None:
                    reference = signature
                assert signature == reference
                if tag == "area_rgb_rms":
                    assert settings["matching"] == "complement_area_rgb_rms"
                    audit = json.loads((path / "intensity_audit.json").read_text())
                    assert audit["views"] == sum(e["diagnostics"] for e in episodes)
                    assert 0 <= audit["max_rms_gap"] < 2e-4
                    audits[side] = audit
                cells[tag, side] = record
        assert audits["near"] == audits["far"]
        n = len(reference[0])
        draws = np.random.default_rng(2701).multinomial(n, np.full(n, 1 / n), DRAWS)
        observed, sampled = {}, {}
        for tag in ("area", "area_rgb_rms"):
            near, far = (cells[tag, side] for side in ("near", "far"))
            observed[tag] = near[1]["mIoU"] - far[1]["mIoU"]
            sampled[tag] = bootstrap(near[3], draws) - bootstrap(far[3], draws)
            lo, hi = np.quantile(sampled[tag], [.025, .975])
            audit = audits["near"] if tag == "area_rgb_rms" else {}
            rows.append(dict(dataset=dataset, images=count, match=tag, near=near[1]["mIoU"], far=far[1]["mIoU"],
                             delta=observed[tag], lo=lo, hi=hi, mean_common_rgb_rms=audit.get("mean_common_rms"),
                             maximum_rgb_rms_gap=audit.get("max_rms_gap")))
        lo, hi = np.quantile(sampled["area_rgb_rms"] - sampled["area"], [.025, .975])
        rows.append(dict(dataset=dataset, images=count, match="change_with_rms", near=None, far=None,
                         delta=observed["area_rgb_rms"] - observed["area"], lo=lo, hi=hi,
                         mean_common_rgb_rms=None, maximum_rgb_rms_gap=None))
    with (OUT / "context_energy_study.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Verified paired near/far contrasts and measured equal RGB edit energy.")


if __name__ == "__main__":
    main()
