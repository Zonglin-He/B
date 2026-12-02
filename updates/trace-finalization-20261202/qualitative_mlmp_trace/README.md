# Matched MLMP and TRACE segmentation examples

[Figure PDF](mlmp_trace_examples.pdf) · [Per-image mIoU](image_miou.csv) · [Replay provenance](provenance.json)

Each row shows Input, MLMP, two-view TRACE, and Ground Truth from one image in a complete archived episode. COCO Object and COCO-CD reuse previously verified TRACE predictions. COCO-Stuff and Waterbirds-Seg replay both methods. Waterbirds-Seg uses the strict 2,568-image test split.

The prediction and ground-truth PNGs store integer label IDs at the evaluator's resolution. The per-case JSON gives the label vocabulary, ordered episode paths relative to the dataset root, configurations, and raw per-image intersection and union counts. Image mIoU averages classes with nonzero union after the evaluator's ignore mask.

The newly replayed TRACE episode counts and the Waterbirds-Seg MLMP episode counts match the archived counts exactly. MLMP repeats for the three COCO cases show small differences from archived episode mIoU. The audit in each case records both sets of counts and scores.

Run the exporter from the TRACE workspace alongside the earlier `export_segmentation_examples.py`, the archived evaluator, the previously verified TRACE masks, and the datasets.
