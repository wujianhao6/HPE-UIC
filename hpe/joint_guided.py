"""Measure encoder-side semantic search on the task-fine-tuned checkpoints."""

import argparse
import time
from pathlib import Path

import cv2
import torch

from .balanced import refine
from .codec import Codec, read_image, to_bgr
from .data import setup
from .eval_dense import models
from .guided import optimize
from .protocol import RATES, ROOTS, images, target, within_budget


def main(task, rate):
    setup(2026)
    torch.backends.cudnn.allow_tf32 = False
    paths = [f"runs/large_{task}/model.pt"] + [
        f"runs/native_{task}{k}/model.pt" for k in (1, 2)
    ]
    nets = models(task, paths)
    codec = Codec(f"runs/joint{rate}/model.pt")
    dst = Path(f"runs/search{rate}/{task}")
    dst.mkdir(parents=True, exist_ok=True)
    cap = target(task, rate)["bpp"]
    t = time.time()
    for i, name in enumerate(images(task)):
        p = ROOTS[task] / name
        stream = dst / (p.stem + ".hpe")
        png = stream.with_suffix(".png")
        if stream.is_file() and png.is_file():
            continue
        x = read_image(p, "cuda")
        raw = optimize(codec, nets, x, cap, 12)
        best = refine(codec, nets, x, cap, raw, 16)
        assert within_budget(len(best), x.numel() // 3, cap)
        stream.write_bytes(best)
        y = codec.decode(stream.read_bytes())
        if not cv2.imwrite(str(png), to_bgr(y), [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise IOError(png)
        if i % 25 == 0:
            print(
                task,
                i + 1,
                round(time.time() - t, 1),
                len(best),
                round(24 * len(best) / x.numel(), 5),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["suim", "usod"])
    p.add_argument("rate", type=int, choices=RATES)
    args = p.parse_args()
    main(args.task, args.rate)
