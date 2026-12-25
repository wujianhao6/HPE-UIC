<p align="center">
  <img src="assets/banner.svg" width="100%" alt="HPE-UIC · Underwater compression with hybrid priors · Pattern Recognition 2026">
</p>

<h2 align="center">Underwater Image Compression for Human and Machine Visions<br>with Hybrid Priors Embedding</h2>

<p align="center">
  Jianhao Wu &nbsp; · &nbsp; Zhanhong Lu &nbsp; · &nbsp; Yudong Mao &nbsp; · &nbsp; Shanshan Wang &nbsp; · &nbsp; Qiuping Jiang
</p>

<p align="center">
  <a href="https://doi.org/10.1016/j.patcog.2025.112754"><img alt="Pattern Recognition 2026 paper" src="https://img.shields.io/badge/Pattern_Recognition_2026-Paper-095675?style=flat-square"></a>
  <a href="docs/evaluation.md"><img alt="SUIM, RUOD and USOD10K evaluation" src="https://img.shields.io/badge/Evaluation-SUIM_·_RUOD_·_USOD10K-087F80?style=flat-square"></a>
  <a href="checkpoints"><img alt="Three models in Safetensors format" src="https://img.shields.io/badge/Models-Safetensors-116C65?style=flat-square"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#models">Models</a> &nbsp; · &nbsp;
  <a href="docs/training.md">Training</a> &nbsp; · &nbsp;
  <a href="docs/evaluation.md">Results and evaluation</a> &nbsp; · &nbsp;
  <a href="#citation">Citation</a>
</p>

**HPE-UIC** compresses underwater photographs using two sources of prior information. A transmission map guides the encoder. A learned codebook supplies texture features to the decoder. The decoder needs only the bitstream and its matching checkpoint.

This repository contains a reimplementation of the [paper](https://doi.org/10.1016/j.patcog.2025.112754) and extensions for semantic segmentation, object detection and saliency detection. The **three released models** use downstream supervision during training. All three encode and decode RGB images without a task network. See [differences from the paper](docs/training.md#differences-from-the-paper) for the model substitutions and the SUIM-only training recipe.

## Example reconstructions

| [Input](examples/reef.png) | [Low rate](examples/reef-10.png) | [Medium rate](examples/reef-16.png) | [High rate](examples/reef-32.png) |
| :---: | :---: | :---: | :---: |
| ![Turtle swimming over coral](examples/reef.png) | ![Low-rate reconstruction](examples/reef-10.png) | ![Medium-rate reconstruction](examples/reef-16.png) | ![High-rate reconstruction](examples/reef-32.png) |
| 1,536 × 1,024 | [10,313 bytes](examples/reef-10.hpe) · 0.05245 bpp | [15,945 bytes](examples/reef-16.hpe) · 0.08110 bpp | [23,902 bytes](examples/reef-32.hpe) · 0.12157 bpp |

Click a heading for the full-resolution image or a byte count for the actual stream. The [illustration from VQ-UIC](https://github.com/wujianhao6/VQ-UIC/blob/281abbb9fa9ac2a132cb771e1024ca04b737512c/examples/reef.png) was generated for demonstration and is separate from the test datasets. All examples use direct CPU encoding and decoding. The rates include the complete HPE2 header and checksums.

## Quick start

Use Linux, Python 3.11 and a C++17 compiler (g++). The demo runs on CPU with the supplied files. For GPU acceleration, use matching [PyTorch and torchvision](https://pytorch.org/get-started/locally/) builds.

```bash
git clone https://github.com/wujianhao6/HPE-UIC.git
cd HPE-UIC
python -m pip install -r requirements.txt
bash scripts/build.sh
sha256sum -c checkpoints/SHA256SUMS
python -m hpe.codec decode checkpoints/hpe-uic-16.safetensors \
    examples/reef-16.hpe outputs/reconstruction.png --device cpu
```

To try a different image, change the input path in the following commands.

```bash
model=checkpoints/hpe-uic-16.safetensors
python -m hpe.codec encode "$model" examples/reef.png outputs/image.hpe --budget 0.083
python -m hpe.codec decode "$model" outputs/image.hpe outputs/image.png
```

The CLI uses CUDA when available. The budget is an upper bound in bits per original pixel. The encoder adjusts its working resolution and quantization gain to fit the actual file size. Very small budgets may leave too few bytes for a valid stream. The decoder restores the input dimensions.

## Models

| Checkpoint | Training run | Example budget | Codebook |
| :--- | :--- | ---: | ---: |
| [HPE-UIC 10](checkpoints/hpe-uic-10.safetensors) | `joint10` | 0.054 bpp | 4,096 × 192 |
| [HPE-UIC 16](checkpoints/hpe-uic-16.safetensors) | `joint16` | 0.083 bpp | 4,096 × 192 |
| [HPE-UIC 32](checkpoints/hpe-uic-32.safetensors) | `joint32` | 0.126 bpp | 4,096 × 192 |

The models were trained on SUIM, RUOD and USOD10K. Use the **same checkpoint file** at both ends. The stream records the first eight bytes of the file's SHA-256 digest. Re-exporting a training checkpoint changes this identifier, even if all tensors are identical.

## How it works

| Stage | Role | Implementation |
| :--- | :--- | :--- |
| Physical prior | A two-stage attention module fuses RGB features with features from an estimated transmission map. | [ATFM](hpe/net.py) |
| Entropy coding | A mean-scale hyperprior and five channel groups supply probabilities for arithmetic coding. | [Stream format](hpe/codec.py) · [Arithmetic coder](hpe/arithmetic.cpp) |
| Statistical prior | The decoder looks up codewords from the decoded latents. Four attention modules align and combine the two feature paths. No separate index stream is sent. | [Codebook](hpe/prior.py) · [BCAM](hpe/net.py) |

## Experiments

- [Training](docs/training.md) covers the three codec variants, individual stages and eight-GPU schedule.
- [Evaluation](docs/evaluation.md) reports direct codec results on 5,336 test images and lists the separate experiments that run task models during encoding.
- [Scores](docs/summary.json) and [test filenames](docs/test_lists.json) include the full public splits and the fixed-size subset protocol.

Run `python -m unittest discover -s tests -v` after building the arithmetic coder. Tests that need prepared datasets or archived training streams skip automatically when those files are absent.

## Citation

```bibtex
@article{wu2026hpeuic,
  title   = {Underwater image compression for human and machine visions with hybrid priors embedding},
  author  = {Wu, Jianhao and Lu, Zhanhong and Mao, Yudong and Wang, Shanshan and Jiang, Qiuping},
  journal = {Pattern Recognition},
  volume  = {172},
  pages   = {112754},
  year    = {2026},
  doi     = {10.1016/j.patcog.2025.112754}
}
```

## Acknowledgments

We thank the maintainers of [SUIM](https://github.com/xahidbuffon/SUIM), [RUOD](https://github.com/dlut-dimt/RUOD), [USOD10K](https://github.com/LinHong-HIT/USOD10K), [CompressAI](https://github.com/InterDigitalInc/CompressAI), [DINOv2](https://github.com/facebookresearch/dinov2), [SAM 2](https://github.com/facebookresearch/sam2) and [PyTorch Vision](https://github.com/pytorch/vision). The data and evaluation utilities share components with [VQ-UIC](https://github.com/wujianhao6/VQ-UIC). Please follow the terms of the respective datasets and pretrained models.
