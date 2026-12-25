"""Read back complete bitstreams and compare to the actual RGB inputs of downstream tests."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .codec import Codec, to_bgr
from .data import read, setup
from .protocol import RATES, TASKS, images, target, within_budget


def groups(k, paper):
    if paper:
        return [(f"paper{k}", ["paper"])]
    return [
        (f"mix{k}", ["mix", "guided", "balanced"]),
        (f"joint{k}", ["joint", "search"]),
    ]


def verify(a, root):
    setup(912)
    torch.backends.cudnn.allow_tf32 = False
    rows = {}
    t = time.time()
    for model, runs in groups(a.rate, a.paper):
        p = Path("runs", model, "model.pt")
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        codec = Codec(p)
        for prefix in runs:
            key = f"{prefix}{a.rate}"
            for task in TASKS:
                if task == "ruod" and prefix in ("search", "balanced"):
                    continue
                audit = read(f"results/bytes/{key}_{task}.json")
                assert audit["model"] == digest
                assert [r["name"] for r in audit["rows"]] == images(task)
                folder = Path("runs", key, task)
                names = []
                for r in audit["rows"][a.rank :: a.world]:
                    name = Path(r["name"]).stem
                    stream = folder / (name + ".hpe")
                    raw = stream.read_bytes()
                    assert hashlib.sha256(raw).hexdigest() == r["sha256"], stream
                    if raw[:4] == b"HPE1":
                        raw = Path("portable", key, task, stream.name).read_bytes()
                    assert raw[:4] == b"HPE2" and within_budget(
                        len(raw), r["pixels"], target(task, a.rate)["bpp"]
                    )
                    pred = to_bgr(codec.decode(raw))
                    expected = cv2.imread(str(folder / (name + ".png")))
                    assert expected.shape == pred.shape
                    err = cv2.absdiff(pred, expected)
                    peak = int(err.max())
                    delta = int(err.sum())
                    names.append(
                        [r["name"], pred.size, peak, delta, int(np.count_nonzero(err))]
                    )
                    if peak > 1 or delta > 0.001 * pred.size:
                        print("delta", stream, peak, delta / pred.size)
                    if len(names) % 500 == 0:
                        print(key, task, len(names), round(time.time() - t, 2))
                rows[key + "_" + task] = names
                print("decoded", key, task, len(names), round(time.time() - t, 2))
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{a.rate}_{a.rank}_{a.world}.json").write_text(json.dumps(rows))


def summarize(rows):
    n = sum(r[1] for r in rows)
    worst = max(rows, key=lambda r: r[3] / r[1])
    return dict(
        images=len(rows),
        channels=n,
        exact_images=sum(r[2] == 0 for r in rows),
        max_abs=max(r[2] for r in rows),
        mean_abs=sum(r[3] for r in rows) / n,
        different_values=sum(r[4] for r in rows),
        worst_mean_abs=worst[3] / worst[1],
        worst_sample=worst[0],
    )


def merge(a, root):
    result = {}
    all_rows = []
    for k in RATES:
        parts = [read(root / f"{k}_{i}_{a.world}.json") for i in range(a.world)]
        for key in parts[0]:
            task = key.split("_")[-1]
            order = images(task)
            rows = []
            for rank, part in enumerate(parts):
                assert [r[0] for r in part[key]] == order[rank :: a.world]
                rows.extend(part[key])
            result[key] = summarize(rows)
            all_rows.extend(rows)
    assert len(all_rows) == (16008 if a.paper else 54840)
    summary = summarize(all_rows)
    print("HPE2 vs scored PNG", summary)
    path = Path("results") / ("pixels_paper.json" if a.paper else "pixels.json")
    path.write_text(json.dumps(dict(total=summary, groups=result), indent=2))
    assert summary["worst_mean_abs"] <= 0.1, summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rate", type=int, choices=RATES)
    p.add_argument("--world", type=int, default=2)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--paper", action="store_true")
    p.add_argument("--merge", action="store_true")
    args = p.parse_args()
    assert 0 <= args.rank < args.world
    root = Path("runs") / ("pixels_paper" if args.paper else "pixels")
    (merge if args.merge else verify)(args, root)
