# TRACE

**Tracing Confidence Sources for Reliable Test-Time Adaptation in
Open-Vocabulary Semantic Segmentation**

TRACE builds connected candidates from the dense OVSS prediction and measures
how consistently their class is supported when the surroundings change. Each
candidate receives a detached weight in a region-normalized entropy objective.

## Method

The default two-view mode leaves the candidate pixels intact and either
weakens or perturbs their surroundings. For each candidate \(R\), TRACE averages
the original class probability over the candidate tokens in each view and uses
the lower of the two averages:

\[
q_R = \min(s_{\mathrm{tar}}, s_{\mathrm{cf}}).
\]

Use `--trace-reliability two-view-aligned` to take the lower probability at each
token first and then average the resulting shared support within the candidate.
Use `--trace-reliability three-view` for the original formulation, which also
measures residual support for thing candidates and reduces their weight when
it exceeds target support.

## Installation

```bash
cd TRACE
python -m venv .venv
source .venv/bin/activate
pip install -e .

export TRACE_DATA_ROOT=/path/to/datasets
```

TRACE contains its own dense NaCLIP forward, prompt ensemble, public-dataset
loader, overlapping-patch aggregation, metrics, and adaptation loop. The
standard CLIP checkpoint is downloaded to `~/.cache/clip` on first use; set
`TRACE_CHECKPOINT_CACHE` to choose another cache directory.

The vendored CLIP/NaCLIP backbone definitions are MIT licensed. Attribution
and the license text are included under `trace_ovss/resources/`.

## Evaluation

The released configurations in
[`trace_ovss/configs/trace.py`](trace_ovss/configs/trace.py) contain the frozen
dataset-specific values of \(K\), batch size, learning rate, and adaptation
steps.

```bash
trace-ovss \
  --dataset voc20 \
  --output outputs/main_table \
  --seed 0 \
  --trials 1
```

For a clean-data comparison under the MLMP main-table settings, install the
optional OpenCV dependency and select the comparison protocol:

```bash
pip install -e '.[mlmp]'
trace-ovss --dataset voc20 --protocol mlmp-clean --output outputs/mlmp-clean
```

This protocol uses OpenCV bilinear image resizing and nearest-neighbor mask
resizing, batch size 2, a learning rate of 0.001, 10 Adam steps and three
shuffled trials. The sampler uses `--seed` plus the trial index. The run
records these settings and the number of evaluated images. To test the
additional image-level entropy term from MLMP alongside TRACE's region loss,
pass `--cls-entropy-weight 1` and a separate output directory. The default
weight is zero. Candidate budgets still come from TRACE's dataset configs.
See [MLMP, Table 5](https://papers.nips.cc/paper_files/paper/2025/file/6c5b82193c5d8e6aa5806239676ddc97-Paper-Conference.pdf)
and the [authors' configuration](https://github.com/dosowiechi/MLMP/blob/2a887de018b3f2c3b132f69fe806bab12a2d511f/bash/v20/mlmp.sh).

Use `--print-config` to inspect a resolved configuration without loading a
model:

```bash
trace-ovss --dataset coco_stuff --print-config
```

Supported dataset aliases are `voc20`, `voc21`, `pc59`, `pc60`,
`coco_object`, `coco_stuff`, `cityscapes`, `coco_cd`, and
`waterbirds_seg`.

## Sample Data

One licensed COCO-Stuff validation image and its converted semantic mask are
included under `sample_data/coco_stuff/`. This pair is intended only for a
one-image input-pipeline smoke check; it is not a reproduction subset and must
not be used to report benchmark metrics. Its source and license information are
recorded in [`sample_data/ATTRIBUTION.md`](sample_data/ATTRIBUTION.md).

To run TRACE on the included pair:

```bash
trace-ovss \
  --dataset coco_stuff \
  --data-root sample_data \
  --output outputs/sample \
  --workers 0 \
  --max-batches 1
```

The expected directories below are relative to `TRACE_DATA_ROOT`:

| Alias | Directory |
|---|---|
| `voc20`, `voc21`, `pc59`, `pc60` | `VOCdevkit/VOC2012` |
| `coco_object`, `coco_stuff` | `coco_stuff` |
| `cityscapes` | `cityscapes` |
| `coco_cd` | `coco_cd_ovss` |
| `waterbirds_seg` | `waterbirds_seg/correlation_0.95` |

## Repository Layout

- `trace_ovss/method/trace/`: candidates, interventions, reliability, and loss.
- `trace_ovss/models/`: dense CLIP/NaCLIP model flow.
- `trace_ovss/data/`: benchmark datasets, vocabularies, and role metadata.
- `trace_ovss/evaluation/`: patch reconstruction and segmentation metrics.
- `trace_ovss/configs/trace.py`: released best configurations.
- `trace_ovss/cli.py`: clean-validation entry point.
- `sample_data/`: one licensed COCO-Stuff image/mask pair for a smoke check.

Full datasets, checkpoints, generated results, and paper drafts are
intentionally excluded from the repository.
