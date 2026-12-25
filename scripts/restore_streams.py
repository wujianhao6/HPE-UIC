"""Rebuild decoded PNG files from the experiment archive without reading test RGB."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import torch

from hpe.codec import Codec, to_bgr
from hpe.protocol import RATES, TASKS, images, target, within_budget


def restore(args):
    torch.backends.cudnn.allow_tf32 = False
    rate = args.rate
    base = f"{args.group}{rate}" if args.group in ("paper", "joint") else f"mix{rate}"
    if args.group == "search":
        base = f"joint{rate}"
    model = Path(f"runs/{base}/model.pt")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    codec = Codec(model, args.device)
    name = f"{args.group}{rate}"
    for task in args.tasks:
        dst = Path("runs", name, task)
        report = json.loads(Path(f"results/bytes/{name}_{task}.json").read_text())
        assert report["model"] == digest
        rows = report["rows"]
        assert [r["name"] for r in rows] == images(task)
        for j, r in enumerate(rows):
            file = Path(r["name"]).stem + ".hpe"
            actual = dst / file
            raw = actual.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == r["sha256"]
            if raw[:4] == b"HPE1":
                raw = Path("portable", name, task, file).read_bytes()
            assert raw[:4] == b"HPE2" and within_budget(
                len(raw), r["pixels"], target(task, rate)["bpp"]
            )
            png = actual.with_suffix(".png")
            if png.exists() and not args.overwrite:
                continue
            pixels = to_bgr(codec.decode(raw))
            assert pixels.shape[0] * pixels.shape[1] == r["pixels"]
            tmp = png.with_suffix(".tmp.png")
            if not cv2.imwrite(str(tmp), pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise IOError(tmp)
            tmp.replace(png)
            if j % 100 == 0:
                print(name, task, j + 1, len(rows))
        print(name, task, "complete", len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "group", choices=["mix", "guided", "balanced", "joint", "search", "paper"]
    )
    p.add_argument("rate", type=int, choices=RATES)
    p.add_argument("tasks", choices=TASKS, nargs="+")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--overwrite", action="store_true")
    restore(p.parse_args())
