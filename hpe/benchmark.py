"""Encode without labels, then read back the actual bytes in a separate decoder call."""

import argparse
import json
import time
from pathlib import Path

import cv2
import torch

from .codec import Codec, parse, read_image, to_bgr
from .data import setup
from .protocol import RATES, ROOTS, TASKS, checkpoint, images, target, within_budget


def folder(group, rate, task):
    return Path("runs") / f"{group}{rate}" / task


def bench(a):
    setup(912)
    torch.backends.cudnn.allow_tf32 = False
    model = Codec(checkpoint(a.group, a.rate))
    for task in a.tasks:
        dst = folder(a.group, a.rate, task)
        dst.mkdir(exist_ok=True, parents=True)
        names = images(task, a.subset)[a.rank :: a.world]
        cap = target(task, a.rate)["bpp"]
        t = time.time()
        rows = []
        for i, n in enumerate(names):
            src = ROOTS[task] / n
            stream = dst / (src.stem + ".hpe")
            image = dst / (src.stem + ".png")
            if not (image.is_file() and stream.is_file()):
                x = read_image(src, "cuda")
                raw = model.encode(x, cap)
                del x
                stream.write_bytes(raw)
                recon = model.decode(stream.read_bytes())
                if not cv2.imwrite(
                    str(image), to_bgr(recon), [cv2.IMWRITE_PNG_COMPRESSION, 1]
                ):
                    raise IOError(image)
                del recon
            raw = stream.read_bytes()
            tag, (h, w), shape, g, parts = parse(raw)
            assert tag == model.tag and within_budget(len(raw), h * w, cap)
            rows.append(
                dict(
                    name=n,
                    nbytes=len(raw),
                    pixels=h * w,
                    bpp=len(raw) * 8 / (h * w),
                    shape=shape,
                    gain=g / 4096,
                    hyper=len(parts[0]),
                )
            )
            if i % 100 == 0 or i == len(names) - 1:
                print(
                    task,
                    a.rank,
                    i + 1,
                    len(names),
                    round(time.time() - t, 1),
                    round(sum(r["bpp"] for r in rows) / len(rows), 6),
                )
        (dst / f"bytes_{a.rank}_of_{a.world}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rate", choices=RATES, type=int)
    p.add_argument("tasks", choices=TASKS, nargs="+")
    p.add_argument("--group", default="mix")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--subset", action="store_true")
    a = p.parse_args()
    assert 0 <= a.rank < a.world
    bench(a)
