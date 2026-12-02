"""Check paired episode identity and export the normalization sensitivity study."""
from pathlib import Path
import csv
import json
import sys

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parent/"quality_only_supplement"))
from analyze import interval, load_cell

runs = out/"batch_study"
rows = []
for dataset, batch_sizes in (("coco_cd",(4,16,28)),("waterbirds_seg",(2,16))):
    for batch in batch_sizes:
        paths = [runs/f"{dataset}_b{batch}_{mode}"/"quality/result.json"
                 for mode in ("pooled","per_image")]
        if not all(p.is_file() for p in paths):
            continue
        ref, image = (load_cell(p) for p in paths)
        assert ref[0]["method_config"]["weight_normalization"]=="pooled"
        assert image[0]["method_config"]["weight_normalization"]=="per_image"
        assert ref[0]["episode_seed"]==image[0]["episode_seed"]==271227
        assert ref[0]["dataset_config"]==image[0]["dataset_config"]
        for original, alternate in zip(ref[2], image[2], strict=True):
            assert original["diagnostics"]==alternate["diagnostics"]
            assert original["selected_candidates"]==alternate["selected_candidates"]
        lo, hi = interval(image, ref)
        rows.append(dict(dataset=dataset,batch=batch,images=ref[1]["images"],
                         pooled=ref[1]["mIoU"],per_image=image[1]["mIoU"],
                         delta=image[1]["mIoU"]-ref[1]["mIoU"],lo=lo,hi=hi))
if rows:
    with (out/"normalization_study.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    label = {"coco_cd":"COCO-CD","waterbirds_seg":"Waterbirds-Seg"}
    content = []
    for r in rows:
        content.append(
            f"{label[r['dataset']]} & {r['batch']} & {r['pooled']:.2f} & {r['per_image']:.2f} "
            f"& {r['delta']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] "+r"\\"
        )
    (out/"table_normalization.tex").write_text("\n".join(content)+"\n")
print(len(rows),"complete paired batch comparisons")
