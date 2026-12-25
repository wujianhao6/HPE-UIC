"""Parallel RUOD encoding helpers. The primary forward worker checks every file."""

import argparse
import os
import tempfile
import time
from pathlib import Path

import cv2
import torch

from .codec import Codec, read_image, to_bgr
from .data import setup
from .protocol import RATES, ROOTS, images, target, within_budget


def run(a):
    setup(912)
    torch.backends.cudnn.allow_tf32 = False
    root = Path("runs") / f"{a.group}{a.rate}"
    dst = root / "ruod"
    dst.mkdir(parents=True, exist_ok=True)
    names = images("ruod")[::-1]
    cap = target("ruod", a.rate)["bpp"]
    model = Codec(root / "model.pt")
    start = time.time()
    done = 0
    margin = 16 * a.world
    for i in range(a.rank, len(names) - margin, a.world):
        if (dst / Path(names[i]).with_suffix(".png")).exists():
            continue
        if (dst / Path(names[i + margin]).with_suffix(".png")).exists():
            break
        src = ROOTS["ruod"] / names[i]
        path = dst / src.with_suffix(".png").name
        stream = path.with_suffix(".hpe")
        if path.exists() and stream.exists():
            continue
        x = read_image(src, "cuda")
        data = model.encode(x, cap)
        assert within_budget(len(data), x.numel() // 3, cap)
        del x
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            code = Path(tmp) / stream.name
            preview = Path(tmp) / path.name
            code.write_bytes(data)
            out = to_bgr(model.decode(code.read_bytes()))
            if not cv2.imwrite(str(preview), out, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise IOError(path)
            if not path.exists():
                os.replace(code, stream)
                os.replace(preview, path)
                done += 1
        if done % 100 == 0:
            print(a, done, round(time.time() - start, 1))
    print("complete", a, done)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=["paper", "joint"])
    p.add_argument("rate", type=int, choices=RATES)
    p.add_argument("rank", type=int)
    p.add_argument("world", type=int)
    args = p.parse_args()
    assert 0 <= args.rank < args.world
    run(args)
