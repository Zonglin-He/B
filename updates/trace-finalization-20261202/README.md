# TRACE candidate-separation follow-up · 2026-12-02

[Updated paper](paper/main.pdf) · [Table 2 insertion row](paper/table_candidate_separation_row.tex) · [Paired results](results/paired.csv) · [Segmentation examples](paper/figures/segmentation_examples.pdf)

The control forms one mask per predicted query within each model input before the original top-$K$ selection. It computes initial confidence over that mask and uses the same two diagnostic views, objective, schedules, episode order and evaluator as Full TRACE in the component-control suites.

| Dataset | Images | Full TRACE mIoU | Class-union mIoU |
|---|---:|---:|---:|
| COCO Object | 5,000 | 32.58 | 32.10 |
| COCO-CD | 500 | 75.23 | 72.33 |

[Existing TENT batch controls](results/cd_tent_existing.csv) and [existing independent-calibration comparisons](results/independent_confirmation.csv) are included with their original protocols. The segmentation panels use predictions replayed on the original full episodes. [Provenance](results/segmentation_provenance.json) lists the episodes.

The [evidence archive](evidence/paired-class-union.tar.xz) contains the two new protocols, aggregate scores, and episode-level per-class intersections and unions. The CSVs in `results/` give candidate counts and token coverage per image. The [earlier snapshot](../trace-two-view-20261202/) contains the corresponding Full TRACE evidence and base TRACE source. To reproduce the additions, copy the files from `code/` to `outputs/trace_revision/` in the restored earlier runtime, then extract the evidence archive there. With Tectonic installed, `cd paper && tectonic main.tex` rebuilds the manuscript from the included tables and figures.
