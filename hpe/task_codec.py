"""Encode one RGB file with the semantic configuration of the public benchmarks."""

import argparse
from pathlib import Path

import cv2
import torch

from .balanced import refine
from .codec import Codec, read_image, to_bgr
from .data import setup
from .eval_dense import models
from .guide_det import Teacher, guided
from .guided import optimize
from .protocol import RATES, TASKS, target, within_budget


def encode(task, rate, source):
    detector = task == "ruod"
    setup(42 if detector else 2026)
    torch.backends.cudnn.allow_tf32 = False
    cap = target(task, rate)["bpp"]
    path = Path("runs", ("mix" if detector else "joint") + str(rate), "model.pt")
    if detector:
        codec = Codec(path)
        model = Teacher()
        x = read_image(source, "cuda")
        raw = guided(codec, model, x, cap, 10)
    else:
        weights = [f"runs/large_{task}/model.pt"] + [
            f"runs/native_{task}{k}/model.pt" for k in (1, 2)
        ]
        nets = models(task, weights)
        codec = Codec(path)
        x = read_image(source, "cuda")
        raw = optimize(codec, nets, x, cap, 12)
        raw = refine(codec, nets, x, cap, raw, 16)
    pixels = x.numel() // 3
    assert within_budget(len(raw), pixels, cap)
    print(f"{len(raw)} bytes, {len(raw) * 8 / pixels:.6f} bpp, decoder {path}")
    return codec, raw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    p.add_argument("rate", type=int, choices=RATES)
    p.add_argument("source", type=Path)
    p.add_argument("stream", type=Path)
    p.add_argument("--reconstruction", type=Path)
    a = p.parse_args()
    if not torch.cuda.is_available():
        p.error("semantic encoding requires CUDA")
    for file in [a.stream, a.reconstruction]:
        if file and file.exists():
            raise FileExistsError(file)
    if a.stream.suffix != ".hpe":
        p.error("stream must end in .hpe")
    if a.reconstruction and a.reconstruction.suffix != ".png":
        p.error("provide a PNG path")
    codec, raw = encode(a.task, a.rate, a.source)
    a.stream.write_bytes(raw)
    if a.reconstruction:
        img = codec.decode(a.stream.read_bytes())
        if not cv2.imwrite(str(a.reconstruction), to_bgr(img)):
            raise IOError(a.reconstruction)


if __name__ == "__main__":
    main()
