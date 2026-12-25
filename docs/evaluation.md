# Results and evaluation

[Quick start](../README.md#quick-start) · [Training](training.md) · [Full and subset scores](summary.json) · [Test filenames](test_lists.json)

## Direct encoding

The three released checkpoints contain the parameters from `joint10`, `joint16` and `joint32`. The tables below summarize the original runs before Safetensors export. Each rate uses a single codec across all three datasets. No teacher, mask or bounding box is needed to encode a test image. Task networks operate on the decoded RGB output for evaluation.

| Dataset | Metric | Original RGB | Low · 10 | Medium · 16 | High · 32 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| SUIM · 110 images | Mean bpp | — | 0.04781 | 0.07151 | 0.10662 |
| | mIoU | 80.43 | 72.79 | 75.22 | 76.82 |
| | Dice | 86.65 | 79.34 | 82.03 | 83.19 |
| RUOD · 4,200 images | Mean bpp | — | 0.04185 | 0.06281 | 0.08704 |
| | COCO AP | 59.87 | 45.88 | 49.77 | 52.99 |
| | AP50 | 85.83 | 70.07 | 74.76 | 78.54 |
| USOD10K · 1,026 images | Mean bpp | — | 0.04308 | 0.06805 | 0.09592 |
| | Sα | 93.04 | 89.81 | 90.77 | 92.00 |
| | Mean Fβ | 93.97 | 90.16 | 91.15 | 93.24 |

Scores are percentages. Mean bpp averages each file's complete bit count divided by the number of pixels in the original image. The [JSON records](summary.json) also provide a pixel-weighted rate, the maximum bpp and the number of files over budget. The encoder uses a separate per-image upper bound for each task and rate from [Table 1](../hpe/protocol.py).

| Dataset | Low cap | Medium cap | High cap |
| :--- | ---: | ---: | ---: |
| SUIM | 0.054 | 0.083 | 0.126 |
| RUOD | 0.056 | 0.087 | 0.120 |
| USOD10K | 0.052 | 0.084 | 0.122 |

### Matched downstream models

The following low-rate runs share the same per-dataset budgets and downstream evaluators. The actual number of bytes varies by image and codec. Compare the `paper`, `mix` and `joint` rows under `full` with suffix `_native` for SUIM and USOD10K or `_fixed` for RUOD.

| Training recipe | SUIM mIoU | RUOD AP | USOD10K Sα | USOD10K mean Fβ |
| :--- | ---: | ---: | ---: | ---: |
| SUIM-only codec training · `paper10` | 63.33 | 34.23 | 86.59 | 86.38 |
| Three training datasets · `mix10` | 68.70 | 40.20 | 89.05 | 88.93 |
| Downstream supervision · `joint10` | 72.79 | 45.88 | 89.81 | 90.16 |

- **SUIM** uses two DINOv2-B segmentation networks, three scales and horizontal flips. Each class is averaged over images where the ground truth contains that class. The final score averages RI, FV, WR, RO and HD equally. Global confusion-matrix mIoU and boundary F are separate metrics.
- **RUOD** uses two Faster R-CNN ResNet-50 FPN v2 detectors, two scales and horizontal flips. COCO AP averages IoU thresholds from 0.50 through 0.95. `RA_proxy` is a separate same-class, one-to-one recall measure at confidence and IoU thresholds of 0.5.
- **USOD10K** uses two DINOv2-B saliency networks. Calibration uses the validation split. Sα uses α = 0.5. Mean Fβ uses β² = 0.3 and averages 256 thresholds. The maximum and adaptive F-scores are reported separately.

### Optional guided encoding

These experiments run task models during encoding. The encoder predicts targets from the input image and iteratively changes quantized residuals under the file-size cap. No ground-truth test annotations, predictions or auxiliary features are sent. Guidance increases encoding time. Some teachers overlap with the evaluation ensemble, so the results depend on both the codec and the task networks.

| Task and configuration | Metric | Original RGB | Low | Medium | High |
| :--- | :--- | ---: | ---: | ---: | ---: |
| SUIM · `search` + `contour` | mIoU | 81.55 | 79.92 | 79.68 | 80.10 |
| RUOD · `guided` + `adapted` | COCO AP | 59.07 | 50.14 | 53.34 | 55.43 |
| USOD10K · `search` + `large` | Sα | 93.25 | 92.59 | 92.95 | 93.12 |
| USOD10K · `search` + `large` | Mean Fβ | 94.26 | 93.45 | 93.82 | 93.92 |

SUIM and USOD10K use `joint` weights with 12 and 16 optimization steps in two stages. SUIM additionally uses validation-selected SAM 2.1 contour refinement at evaluation. RUOD uses `mix` weights, 10 guided updates and detectors fine-tuned on simulated reconstructions. The guided table uses a different RGB control for each new evaluation setup. Its gains include changes in downstream scoring.

### Test splits

The `full` records cover the complete public test splits. For the `subset` records, we shuffle each sorted list of filenames with seed 2026 and take the first 100 SUIM, 500 RUOD and 300 USOD10K images. The [test lists](test_lists.json) preserve this order. The `target` rows in [summary.json](summary.json) contain the published Table 1 values for reference. For matched comparisons, select runs with the same test images and downstream evaluators.

## Run the experiments

Run [input preparation](training.md#prepare-the-inputs) first. These commands require CUDA. To encode the full test splits and audit the resulting files using only the released codecs, select 10, 16 or 32.

```bash
CODEC_ONLY=1 bash scripts/evaluate.sh 16
```

Streams and decoded PNGs go to `runs/released16/<task>/`. Per-image byte counts and checksums go to `results/bytes/`. A repeated run reuses complete image and stream pairs. Use a fresh experiment directory after changing model files or preprocessing.

For task metrics, first train the downstream ensembles with the [eight-GPU schedule](training.md#eight-gpu-schedule). The repository includes training code for these networks. Their weights are separate from the released codec files.

```bash
for rate in 10 16 32; do
    bash scripts/evaluate.sh "$rate"
done
```

The script scores original and decoded images and writes JSON files under `results/released_native/` and `results/released_fixed/`. For the full training schedule, `python scripts/report.py` summarizes the training runs under `results/`. Archived reference scores remain in `docs/summary.json`. Training randomness, device differences and entropy coding precision can change results.

After the extended training schedule, the optional guided CLI uses its own `runs/` checkpoints. For example, to reconstruct a single SUIM image on CUDA, run

```bash
python -m hpe.task_codec suim 16 examples/reef.png demo.hpe --reconstruction demo.png
python -m hpe.codec decode runs/joint16/model.pt demo.hpe demo-cpu.png --device cpu
```

### Bitstream checks

The default HPE2 format stores a 45-byte overhead including the header and checksums. It uses CPU double precision to select entropy tables. The decoder verifies the stream checksum, checkpoint identifier and decoded residual checksum. Some earlier experiment records used HPE1, which has 46 bytes of overhead and more hardware-dependent probability calculations. Use the HPE2 examples in this repository for cross-machine decoding.
