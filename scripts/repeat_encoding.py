"""Quantify fresh encoder reproducibility separately from bitstream decoding."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from hpe.protocol import ROOTS, images, target, within_budget


def test(task):
    name = images(task)[0]
    src = ROOTS[task] / name
    prefix = "guided" if task == "ruod" else "search"
    archive = Path("runs", prefix + "16", task, src.with_suffix(".hpe").name)
    orig = archive.read_bytes()
    reference = cv2.imread(str(archive.with_suffix(".png")))
    num_pixels = int(np.prod(reference.shape[:2]))
    rows = []
    with tempfile.TemporaryDirectory(dir="runs") as tmp:
        for i in range(2):
            path = Path(tmp, f"{task}{i}.hpe")
            png = path.with_suffix(".png")
            subprocess.run(
                [
                    "python",
                    "-m",
                    "hpe.task_codec",
                    task,
                    "16",
                    str(src),
                    str(path),
                    "--reconstruction",
                    str(png),
                ],
                check=True,
            )
            raw = path.read_bytes()
            assert within_budget(len(raw), num_pixels, target(task, 16)["bpp"])
            diff = cv2.absdiff(reference, cv2.imread(str(png)))
            rows.append(
                dict(
                    bytes=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(),
                    equal=orig == raw,
                    bpp=len(raw) * 8 / num_pixels,
                    mean_abs=float(diff.mean()),
                    max_abs=int(diff.max()),
                )
            )
    return dict(task=task, input=name, archived_bytes=len(orig), runs=rows)


if __name__ == "__main__":
    jobs = []
    for task, gpu in zip(("suim", "ruod", "usod"), ("0", "1", "5")):
        args = [
            "python",
            "-c",
            f'from scripts.repeat_encoding import test,json,Path; Path("runs/repeat_{task}.json").write_text(json.dumps(test("{task}")))',
        ]
        jobs.append(
            subprocess.Popen(args, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))
        )
    assert all(job.wait() == 0 for job in jobs)
    rows = [
        json.loads(Path(f"runs/repeat_{task}.json").read_text())
        for task in ("suim", "ruod", "usod")
    ]
    Path("results/encoder_replay.json").write_text(json.dumps(rows, indent=2))
    for row in rows:
        print(
            row["task"],
            row["archived_bytes"],
            [(a["bytes"], a["equal"], a["mean_abs"]) for a in row["runs"]],
        )
