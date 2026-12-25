import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("data/SUIM")
CLASSES = {"RI": 5, "FV": 6, "WR": 3, "RO": 4, "HD": 1}


def setup(seed):
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def save(obj, path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def pairs(split):
    folder = ROOT / split
    names = sorted(p.name for p in (folder / "images").glob("*.jpg"))
    assert len(names) == (1525 if split == "train_val" else 110), (split, len(names))
    return [
        (folder / "images" / n, folder / "masks" / Path(n).with_suffix(".bmp"))
        for n in names
    ]


def mask8(path, size):
    a = cv2.imread(str(path))
    if a is None:
        raise FileNotFoundError(path)
    b, g, r = cv2.split(cv2.resize(a, size, interpolation=cv2.INTER_NEAREST))
    return (r >> 7) * 4 + (g >> 7) * 2 + (b >> 7)


def prepare():
    setup(42)
    train = pairs("train_val")
    test = pairs("TEST")
    assert not ({p.stem for p, _ in train} & {p.stem for p, _ in test})

    def read(pair):
        p, m = pair
        size = (384, 288)
        im = cv2.resize(cv2.imread(str(p)), size, interpolation=cv2.INTER_AREA)
        return np.dstack([im[:, :, ::-1], mask8(m, size)])

    with ThreadPoolExecutor(12) as pool:
        batch = torch.from_numpy(np.stack(list(pool.map(read, train))))
    ids = torch.randperm(len(train))
    names = [p.name for p, _ in train]
    splits = dict(
        train=[names[i] for i in ids[100:]],
        val=[names[i] for i in ids[:100]],
        test=[p.name for p, _ in test],
    )
    Path("data/split.json").write_text(json.dumps(splits, indent=2))
    print(batch.shape, torch.bincount(batch[..., 3].flatten().long()))
    save(dict(batch=batch[ids], names=splits["val"] + splits["train"]), "data/suim.pt")


def cached():
    d = torch.load("data/suim.pt", map_location="cpu", weights_only=True, mmap=True)
    return d["batch"].permute(0, 3, 1, 2).cuda(), d["names"]


def augment(x, hw, colour=0.12, crop=0.35):
    b = len(x)
    rnd = lambda *shape: torch.rand(b, *shape, device=x.device) * 2 - 1
    s = 1 - (rnd(1) + 1) * crop / 2
    scale = torch.cat([s * rnd(1).sign(), s], 1)
    aff = torch.cat((torch.diag_embed(scale), ((1 - s) * rnd(2))[:, :, None]), 2)
    grid = F.affine_grid(aff, (b, 3, *hw), align_corners=False)
    im = F.grid_sample(
        x[:, :3].float() / 255, grid, padding_mode="border", align_corners=False
    )
    target = F.grid_sample(x[:, 3:].float(), grid, mode="nearest", align_corners=False)[
        :, 0
    ].long()
    im = (
        im * (1 + rnd(3, 1, 1) * colour)
        + rnd(
            1,
            1,
            1,
        )
        * colour
        * 0.45
    ).clamp(0, 1)
    return im, target


if __name__ == "__main__":
    prepare()


def read(path):
    return json.loads(Path(path).read_text())


def allowed(task):
    prefix = {"suim": "train_val/images/", "ruod": "RUOD_pic/train/"}[task]
    reject = {
        Path(p).name
        for _, p in read("results/overlap.json")["exact_overlaps"]
        if p.startswith(prefix)
    }
    names = (
        read("data/split.json")["train"]
        if task == "suim"
        else [r["file_name"] for r in read("data/ruod_train_coco.json")["images"]]
    )
    return set(names) - reject


def cache(task):
    def load(name):
        return torch.load(
            "data/" + name + ".pt", weights_only=True, map_location="cpu", mmap=True
        )

    if task == "suim":
        d = load("suim")
        names = d["names"]
        allowed_names = allowed(task)
        idx = [i for i, n in enumerate(names) if n in allowed_names]
        x = d["batch"][idx]
    else:
        x = load("mix_" + task)
        if task == "ruod":
            allowed_names = allowed(task)
            idx = [
                i
                for i, r in enumerate(read("data/ruod_train_coco.json")["images"])
                if r["file_name"] in allowed_names
            ]
            x = x[idx]
    print(task, len(x))
    return x.permute(0, 3, 1, 2)
