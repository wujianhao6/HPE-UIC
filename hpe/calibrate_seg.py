"""Fit segmentation logit offsets on held-out SUIM training images only."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import CLASSES, allowed, mask8, read, setup
from .dense import resize
from .eval_dense import batches, models, stats
from .metrics import seg_scores
from .net import load
from .protocol import RATES, ROOTS, images
from .refine import degrade


def quality(pred, gt):
    # Same class averaging as the reported metric.
    scores = []
    for k in CLASSES.values():
        a, b = pred == k, gt == k
        inter = (a & b).sum((1, 2))
        union = (a | b).sum((1, 2))
        scores.append((inter / union.clamp_min(1))[b.any((1, 2))].mean())
    return torch.stack(scores).mean()


@torch.no_grad()
def fit(nets):
    from .eval_dense import predict

    names = read("data/split.json")["val"]
    assert len(names) == 100 and not (set(names) & allowed("suim"))
    root = Path("data/SUIM/train_val")
    codec = load("runs/mix10/model.pt")
    tensors = []
    labels = []
    for i in range(0, len(names), 4):
        sub = names[i : i + 4]
        x = np.stack(
            [
                cv2.resize(cv2.imread(str(root / "images" / n)), (640, 480))[:, :, ::-1]
                for n in sub
            ]
        )
        gt = np.stack(
            [
                mask8(root / "masks" / Path(n).with_suffix(".bmp"), (160, 120))
                for n in sub
            ]
        )
        x = torch.from_numpy(x).cuda().permute(0, 3, 1, 2).float() / 255
        for im in (x, degrade(codec, x, (320, 448))):
            tensors.append(resize(predict(nets, im), (120, 160)))
            labels.append(torch.from_numpy(gt).cuda())
    l = torch.cat(tensors)
    y = torch.cat(labels)
    bias = torch.zeros(8, device="cuda")
    start = quality(l.argmax(1), y)
    active = list(CLASSES.values())
    for radius in [1.0, 0.4]:
        for k in active:
            logits = l + bias[None, :, None, None]
            val = logits[:, k].clone()
            logits[:, k] = -1e5
            other, index = logits.max(1)
            candidates = [0, -radius, radius, -radius * 2, radius * 2]
            scores = [
                quality(torch.where(val + s > other, k, index), y)
                - 0.0004 * (s + bias[k]) ** 2
                for s in candidates
            ]
            bias[k] += candidates[int(torch.stack(scores).argmax())]
    end = quality((l + bias[None, :, None, None]).argmax(1), y)
    return dict(
        source="SUIM validation, clean and decoded",
        n=100,
        before=100 * start.item(),
        after=100 * end.item(),
        bias=bias.tolist(),
    )


def evaluate(nets, run, params):
    folder = ROOTS["suim"] if run == "original" else Path("runs") / run / "suim"
    rows = []
    items = [
        (
            folder / n if run == "original" else folder / Path(n).with_suffix(".png"),
            ROOTS["suim"].parent / "masks" / Path(n).with_suffix(".bmp"),
        )
        for n in images("suim")
    ]
    for sub, scores in batches(nets, items, 4):
        pred = (
            resize(scores, (240, 320))
            + torch.tensor(params["bias"], device="cuda")[None, :, None, None]
        )
        for (p, m), label in zip(sub, pred.argmax(1).byte().cpu().numpy()):
            gt = mask8(m, (320, 240))
            cm = np.bincount((gt * 8 + label).ravel(), minlength=64).reshape(8, 8)
            rows.append(dict(name=p.stem, seg=seg_scores(label, gt), cm=cm.tolist()))
    return dict(
        calibration=params,
        rows=rows,
        full=stats("suim", rows),
        subset=stats("suim", rows[:100]),
    )


if __name__ == "__main__":
    setup(2026)
    paths = [
        f"runs/{prefix}suim{i}/model.pt" for i in (1, 2) for prefix in ("", "native_")
    ]
    nets = models("suim", paths)
    root = Path("results/calibrated")
    root.mkdir(parents=True, exist_ok=True)
    path = root / "seg.json"
    if not path.exists():
        path.write_text(json.dumps(fit(nets), indent=2))
    params = read(path)
    print(params)
    for run in ["original"] + [f"{t}{k}" for t in ("guided", "mix") for k in RATES]:
        result = evaluate(nets, run, params)
        (root / f"{run}_suim.json").write_text(json.dumps(result, indent=2))
        print(run, result["full"])
