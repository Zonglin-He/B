# TRACE two-view study · 2026-12-02

[Read the revised manuscript](paper/main.pdf) or browse the [LaTeX source](paper/main.tex), [TRACE source and experiment scripts](code/), and [result tables](results/).

- [Matched main table](results/quality_only_supplement/matched_main.csv) covers the eight datasets with local MLMP re-runs and reports paired intervals. The original two-view quality-only TRACE is above MLMP on seven datasets. The largest differences are +4.19 points on COCO-CD and +2.22 on COCO Object.
- [Perturbation controls](results/quality_only_supplement/perturbation_ranks.csv), [ViT-B/16 comparisons](results/trace_revision/backbone_score_external_contrasts.csv), and [Waterbirds-Seg calibration](results/trace_revision/backbone_score_waterbirds_calibration.csv) use the populations and recipes documented in the manuscript.
- [Selective protection and score refresh](results/trace_revision/selective_probe_validation.csv) includes the negative and uncertain comparisons. On COCO Object, one-pair TRACE reaches 32.35 mIoU at 22.41 ms/image, the five-update MLMP reaches 32.51 at 23.54, and the matched confidence control reaches 32.44 at 20.38. On the 332 reserved COCO-CD images, the two initial groups outperform the refreshed variants at four diagnostic forwards per image.

## Rebuild the paper

With Tectonic installed, run these commands from this update directory. The paper directory includes the recorded tables, bibliography and paper figure.

```sh
sha256sum -c SHA256SUMS
cd paper
tectonic main.tex
```

## Restore experiment evidence

The archives preserve the original relative paths for run protocols, aggregate and episode-level results, calibration manifests, and execution logs. The two larger XZ archives are stored in numbered pieces. From this update directory, run:

```sh
sha256sum -c SHA256SUMS
tar -xJf evidence/reproduction-and-alignment.tar.xz -C code
for name in matched-table-and-reviewer-controls revision-studies; do
    cat "evidence/$name.tar.xz.part-"* | tar -xJf - -C code
done
mkdir -p code/outputs/quality_only_table1/source
cp -R code/trace_ovss code/outputs/quality_only_table1/source/
```

The [provenance record](provenance.json) identifies the local TRACE baseline revision and pins the evaluated upstream MLMP files by hash. The experiment scripts expect the upstream MLMP runtime, datasets, weights, and a compatible GPU environment at the paths described by the source and protocols. The package contains the current TRACE implementation, its tests, scientific outputs, and the illustrative panels embedded in the paper. Dataset archives, pretrained checkpoints, third-party runtime trees, and original reviewer correspondence are outside the delivery scope.
