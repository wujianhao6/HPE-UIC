"""Score RUOD with category-aware COCO AP and a separately labeled recall proxy."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from .data import read, setup
from .det import DetectionSet, collate, count_match, detector, fuse
from .protocol import images


@torch.inference_mode()
def predict(nets, batch):
    groups = [[] for _ in batch]
    for net in nets:
        for short, long in [(512, 800), (672, 1024)]:
            net.transform.min_size = (short,)
            net.transform.max_size = long
            for flip in (False, True):
                with torch.autocast("cuda", torch.bfloat16):
                    pred = net([x.flip(2) if flip else x for x in batch])
                for x, res, g in zip(batch, pred, groups):
                    if flip:
                        res["boxes"][:, 0::2] = x.shape[2] - res["boxes"][:, [2, 0]]
                    g.append(
                        {
                            k: v.cpu().float() if k != "labels" else v.cpu()
                            for k, v in res.items()
                        }
                    )
    return [fuse(g) for g in groups]


def shard(a, dst):
    folder = "original" if a.run == "original" else Path("runs") / a.run / "ruod"
    ds = DetectionSet("test", folder)
    order = {r["file_name"]: i for i, r in enumerate(ds.data["images"])}
    ids = [order[name] for name in images("ruod")[a.rank :: a.world]]
    nets = []
    for seed in [1, 2]:
        net = detector(False)
        cp = torch.load(
            f"runs/ruod{seed}/{a.weights}.pt", map_location="cpu", weights_only=True
        )
        print("seed", seed, "epoch", cp["epoch"])
        net.load_state_dict(cp["model"])
        nets.append(net.eval().requires_grad_(False))
    # Bucket by aspect ratio to limit internal padding. No annotation information is used.
    ids.sort(
        key=lambda i: ds.data["images"][i]["height"] / ds.data["images"][i]["width"]
    )
    loader = DataLoader(
        Subset(ds, ids),
        batch_size=a.batch,
        collate_fn=collate,
        num_workers=3,
        pin_memory=True,
    )
    t = time.time()
    rows = []
    for j, (imgs, gts, meta) in enumerate(loader):
        batch = [im.cuda(non_blocking=True).float() / 255 for im in imgs]
        preds = predict(nets, batch)
        for img, res, gt, r in zip(imgs, preds, gts, meta):
            hits, total = count_match(res, gt)
            boxes = res["boxes"].clone()
            boxes[:, 0::2] *= r["width"] / img.shape[2]
            boxes[:, 1::2] *= r["height"] / img.shape[1]
            boxes[:, 2:] -= boxes[:, :2]
            dets = [
                dict(image_id=r["id"], category_id=c, score=s, bbox=b)
                for b, c, s in zip(
                    boxes.tolist(), res["labels"].tolist(), res["scores"].tolist()
                )
                if b[2] > 0 and b[3] > 0
            ]
            rows.append(
                dict(id=r["id"], name=r["file_name"], tp=hits, gt=total, dets=dets)
            )
        if j % 25 == 0:
            print(a.run, a.rank, len(rows), len(ids), round(time.time() - t, 1))
    assert len(rows) == len(ids)
    dst.mkdir(parents=True, exist_ok=True)
    path = dst / f"pred_{a.rank}_{a.world}.json"
    path.with_suffix(".tmp").write_text(json.dumps(rows))
    path.with_suffix(".tmp").replace(path)


def score(rows):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco = COCO("data/ruod_test_coco.json")
    coco.dataset.setdefault("info", {})
    ev = COCOeval(coco, coco.loadRes([d for r in rows for d in r["dets"]]), "bbox")
    ev.params.imgIds = [r["id"] for r in rows]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    tp = sum(r["tp"] for r in rows)
    gt = sum(r["gt"] for r in rows)
    return dict(
        n=len(rows),
        mAP=100 * ev.stats[0],
        AP50=100 * ev.stats[1],
        AP75=100 * ev.stats[2],
        AR100=100 * ev.stats[8],
        RA_proxy=100 * tp / gt,
        hits=tp,
        objects=gt,
    )


def merge(a, dst):
    rows = [r for i in range(a.world) for r in read(dst / f"pred_{i}_{a.world}.json")]
    names = images("ruod")
    small = set(images("ruod", True))
    assert len(rows) == len(names) and {r["name"] for r in rows} == set(names)
    report = dict(
        full=score(rows),
        subset=score([r for r in rows if r["name"] in small]),
        views=8,
        rows=[{k: v for k, v in r.items() if k != "dets"} for r in rows],
    )
    print(report["full"], report["subset"])
    out = Path("results") / a.group
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.run}_ruod.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--world", type=int, default=2)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--group", default="fixed")
    p.add_argument("--weights", default="model")
    p.add_argument("--merge", action="store_true")
    a = p.parse_args()
    setup(2026)
    out = Path("runs") / a.run / f"det_{a.group}"
    (merge if a.merge else shard)(a, out)
