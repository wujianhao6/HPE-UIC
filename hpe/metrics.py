import cv2
import numpy as np

from .data import CLASSES


def edge(mask):
    out = np.zeros_like(mask, dtype=bool)
    out[:, :-1] |= mask[:, :-1] != mask[:, 1:]
    out[:-1] |= mask[:-1] != mask[1:]
    out[:-1, :-1] |= mask[:-1, :-1] != mask[1:, 1:]
    return out


def boundary(a, b):
    a, b = edge(a), edge(b)
    if not a.any() or not b.any():
        return float(not (a.any() or b.any()))
    r = int(np.ceil(0.008 * np.linalg.norm(a.shape)))
    ys, xs = np.ogrid[-r : r + 1, -r : r + 1]
    kernel = ((xs * xs + ys * ys) <= r * r).astype("uint8")
    p = cv2.dilate(b.astype("uint8"), kernel)[a].mean()
    q = cv2.dilate(a.astype("uint8"), kernel)[b].mean()
    return 2 * p * q / (p + q) if p + q else 0.0


def seg_scores(pred, truth):
    metrics = {}
    for name, idx in CLASSES.items():
        a = pred == idx
        b = truth == idx
        if b.any():
            inter = (a & b).sum()
            metrics[name] = [
                inter / (a | b).sum(),
                2 * inter / (a.sum() + b.sum()),
                boundary(a, b),
            ]
    return metrics


def reduce_seg(rows):
    items = {
        key: 100 * np.mean([r[key] for r in rows if key in r], axis=0)
        for key in CLASSES
        if any(key in r for r in rows)
    }
    if len(items) != 5:
        raise ValueError("missing SUIM class")
    iou, dice, f = np.mean(list(items.values()), axis=0)
    return dict(
        mIoU=iou, dice=dice, boundary_F=f, **{k: v[0] for k, v in items.items()}
    )
