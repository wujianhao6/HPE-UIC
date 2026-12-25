"""Rebuild bitrate statistics from bytes, fail on missing, extra or damaged streams."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .codec import parse
from .protocol import (
    RATES,
    ROOTS,
    SIZES,
    TASKS,
    checkpoint,
    images,
    target,
    within_budget,
)


def summarize(rows, cap):
    return dict(
        n=len(rows),
        bpp=float(np.mean([r["bpp"] for r in rows])),
        weighted_bpp=8 * sum(r["bytes"] for r in rows) / sum(r["pixels"] for r in rows),
        max_bpp=max(r["bpp"] for r in rows),
        budget=cap,
        n_exceeded=sum(r["bpp"] > cap for r in rows),
    )


def audit(folder, task, cap, tag):
    names = images(task)
    want = {Path(n).stem for n in names}
    for pattern in ("*.hpe", "*.png"):
        assert want == {p.stem for p in folder.glob(pattern)}, folder
    rows = []
    for name in names:
        root = folder / Path(name).stem
        raw = root.with_suffix(".hpe").read_bytes()
        mid, (h, w), shape, g, parts = parse(raw)
        assert mid == tag
        with (
            Image.open(ROOTS[task] / name) as src,
            Image.open(root.with_suffix(".png")) as output,
        ):
            assert src.size == output.size == (w, h)
            output.verify()
        assert within_budget(len(raw), h * w, cap)
        rows.append(
            dict(
                name=name,
                bytes=len(raw),
                pixels=h * w,
                shape=shape,
                gain=g / 4096,
                bpp=8 * len(raw) / (h * w),
                hyper=len(parts[0]),
                sha256=hashlib.sha256(raw).hexdigest(),
            )
        )
    n = SIZES[task][0]
    return dict(subset=summarize(rows[:n], cap), full=summarize(rows, cap), rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rate", type=int, choices=RATES)
    p.add_argument("task", choices=TASKS)
    p.add_argument("--group", default="mix")
    a = p.parse_args()
    name = f"{a.group}{a.rate}"
    model = checkpoint(a.group, a.rate)
    tag = hashlib.sha256(model.read_bytes()).digest()
    report = audit(
        Path("runs") / name / a.task, a.task, target(a.task, a.rate)["bpp"], tag[:8]
    )
    out = Path("results/bytes")
    out.mkdir(exist_ok=True, parents=True)
    (out / f"{name}_{a.task}.json").write_text(
        json.dumps(dict(model=tag.hex(), **report), indent=2)
    )
    print(name, a.task, report["full"])
