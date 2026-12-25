# Training HPE-UIC

[Quick start](../README.md#quick-start) · [Results and evaluation](evaluation.md)

Use a fresh clone for training. The [three checkpoints](../checkpoints) are ready for inference. Training writes separate files under `runs/` and leaves the release weights unchanged.

## Differences from the paper

The reimplementation follows the two-prior design in Figures 2–5 of the [paper](https://doi.org/10.1016/j.patcog.2025.112754). The original training images, complete model configuration and downstream checkpoints were unavailable for this reconstruction.

| Component | Implementation in this repository |
| --- | --- |
| Internal physical prior | A fixed blue/green dark-channel estimator approximates the transmission map. Two stages of local and global attention fuse its features with RGB features. |
| Entropy model | The backbone starts from CompressAI's `mbt2018-mean` quality 1. Five channel groups of 16, 16, 32, 48 and 80 symbols per spatial location use previously decoded groups to adjust the conditional scales. The paper describes a modified ELIC. The full checkerboard spatial context is omitted here. |
| External statistical prior | The prior uses 1,421 SUIM, 5,179 RUOD and 4,000 USOD10K training images ranked by a contrast and texture proxy. This replaces the original collection and BRISQUE and task-based selection. K-means initializes a 4,096 × 192 codebook. Reconstruction, perceptual, quantization and adversarial losses train the prior. |
| Reconstruction | Four BCAM stages combine a frozen auxiliary decoder with the main decoder. Attention uses 8 × 8 windows, offset propagation and grouped deformable convolution. |
| Training split | From SUIM's 1,525 training and validation images, 100 are held out and 4 duplicates excluded. This leaves 1,421 training images instead of the paper's 1,535. RUOD retains 9,424 of 9,800 training images. USOD10K uses 7,178 training pairs. The duplicate check is byte-based and may miss visually similar frames. |

The `paper` run approximates the SUIM-only codec training schedule. The `mix` and `joint` runs extend it with multi-dataset training. All three use the same public-data prior and the architectural choices above.

## Prepare the inputs

The training scripts target Linux, Python 3.11, PyTorch 2.7, CUDA GPUs with bfloat16 support, g++, curl, Bash, tmux and flock. Run all commands from the repository root in the same Python environment. Preparation downloads large datasets, creates training caches and compiles the arithmetic coder.

```bash
python -m pip install -r requirements-train.txt
source scripts/env.sh
bash scripts/prepare.sh
```

[prepare.sh](../scripts/prepare.sh) lists URLs for [SUIM](https://www.kaggle.com/datasets/ashish2001/semantic-segmentation-of-underwater-imagery-suim), [RUOD](https://www.kaggle.com/datasets/abedhossain/ruod-himu) and [USOD10K](https://www.kaggle.com/datasets/wxli408/usod10k). If Kaggle requires sign-in, download the matching original archives and place them at `data/suim.zip`, `data/ruod.zip` and `data/usod.zip`. Preparation checks the [archive and weight digests](../scripts/inputs.sha256), generates split lists and compares test files against their source archives. Third-party models stay under `weights/`.

## Eight-GPU schedule

Run the following once in a prepared checkout with GPUs 0–7 available. Start from an environment where tmux jobs use the same Python interpreter as the build. The launcher creates separate sessions named `pr_*` and returns while the jobs run.

```bash
EXTENDED=1 LONG_TRAIN=1 CONTOUR=1 bash scripts/reproduce8.sh
python scripts/status.py
```

The base schedule trains the prior, `mix` codecs and downstream models, then evaluates direct and task-guided coding. `EXTENDED=1` adds the `joint` codecs, large task networks and multi-stage search. `LONG_TRAIN=1` schedules five SUIM-only runs. `CONTOUR=1` adds SAM 2.1 contour experiments when the extended schedule is enabled.

Jobs share GPU time across rates, tasks and evaluation shards. Each model has its own optimizer. Progress and exit codes are under `logs/`. The complete schedule ends when `logs/complete.exit` contains `0`. Check individual logs if a stage fails. Start a new full schedule in a separate checkout to avoid mixing experiments.

## Train individual codecs

For a smaller experiment, use the steps below **instead of** the eight-GPU launcher. First train the shared prior, then choose a codec recipe. Here `16` means λ = 16 × 10⁻⁴.

```bash
python -m hpe.prior
python -m hpe.train paper16 16
```

The SUIM-only recipe runs 2,000 epochs with batch size 16, random flips, Adam and initial learning rate 0.0001. It multiplies the learning rate by 0.3 at 65% and 90% of training. Its objective is estimated rate plus λ times the sum of pixel MSE on a 0–255 scale, latent alignment MSE and VGG16 feature L1. The five supported rate IDs are 10, 16, 32, 75 and 150.

To train the models used in this release, start from the same prior. Train the three frozen teachers once and use the matching `mix` checkpoint for each `joint` run.

```bash
python -m hpe.dense suim 1
python -m hpe.dense usod 1
python -m hpe.det 1
for rate in 10 16 32; do
    python -m hpe.train "mix$rate" "$rate" --mixed --steps 3000
    python -m hpe.joint "$rate"
done
python scripts/export.py --out outputs/checkpoints
sha256sum -c outputs/checkpoints/SHA256SUMS
```

- **Mixed training** uses batches of 6 SUIM, 5 RUOD and 5 USOD10K images, foreground weighting, color jitter and cropping.
- **Joint fine-tuning** cycles through the three tasks for 12,000 steps, with eight 192 × 256 crops per step. The loss combines rate, foreground-weighted pixel loss, latent alignment, perceptual loss with weight 6 and a task term with weight 0.18. See [joint.py](../hpe/joint.py) for the exact scaling and teacher outputs.
- **Export** writes only model tensors, then verifies every key, dtype and value. Keep the checkpoint file that produced each stream.

Append `--resume` to the original `hpe.train` command to resume from `last.pt`. The `joint` routine restores its own saved state automatically. The separate downstream evaluation ensembles require more checkpoints than the three training teachers. See [evaluation](evaluation.md#run-the-experiments).
