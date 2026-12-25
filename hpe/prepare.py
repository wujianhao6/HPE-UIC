"""Generate shared 384 x 288 RGB + mask/ROI training caches."""

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import save, setup


def read(name):
    return json.loads(Path("data", name + ".json").read_text())


def cache():
    setup(123)
    annotations = read("ruod_train_coco")
    boxes = defaultdict(list)
    for a in annotations["annotations"]:
        boxes[a["image_id"]].append(a["bbox"])

    def ruod(rec):
        name = rec["file_name"]
        im = cv2.imread("data/ruod/train/" + name)
        im = cv2.resize(im, (384, 288), interpolation=cv2.INTER_AREA)
        roi = np.zeros((288, 384), np.uint8)
        for x, y, w, h in boxes[rec["id"]]:
            l, t = int(x * 384 / rec["width"]), int(y * 288 / rec["height"])
            r, b = int((x + w) * 384 / rec["width"]), int((y + h) * 288 / rec["height"])
            roi[max(0, t) : b, max(0, l) : r] = 1
        return np.dstack([im[:, :, ::-1], roi])

    def usod(pair):
        p, m = pair
        im = cv2.resize(cv2.imread(p), (384, 288))
        mask = cv2.resize(cv2.imread(m, 0), (384, 288), interpolation=cv2.INTER_NEAREST)
        return np.dstack([im[:, :, ::-1], (mask > 127).astype(np.uint8)])

    ids = set(read("usod_TR"))
    items = [(p, m) for p, m in read("usod_train") if Path(p).stem in ids]
    assert len(items) == 7178 and len(annotations["images"]) == 9800
    for name, fn, records in [
        ("ruod", ruod, annotations["images"]),
        ("usod", usod, items),
    ]:
        with ThreadPoolExecutor(12) as pool:
            out = torch.empty(len(records), 288, 384, 4, dtype=torch.uint8)
            for i, item in enumerate(pool.map(fn, records)):
                out[i].copy_(torch.from_numpy(item))
        print(name, out.shape, flush=True)
        save(out, "data/mix_" + name + ".pt")


if __name__ == "__main__":
    cache()
