"""Train fixed, independent public-data substitutes for unspecified RUOD and USOD weights."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import batched_nms, box_iou

from .data import allowed, save, setup


def read(path):
    return json.loads(Path(path).read_text())


def image_path(p, folder):
    if folder == "original":
        return Path(p)
    return Path(folder) / (Path(p).stem + ".png")


class DetectionSet(Dataset):
    def __init__(self, split, folder="original", train=False):
        self.data = read(f"data/ruod_{split}_coco.json")
        if split == "train":
            ok = allowed("ruod")
            self.data["images"] = [
                r for r in self.data["images"] if r["file_name"] in ok
            ]
        self.ann = defaultdict(list)
        self.train = train
        self.split = split
        self.folder = folder
        for a in self.data["annotations"]:
            x, y, w, h = a["bbox"]
            if w > 0 and h > 0:
                self.ann[a["image_id"]].append((x, y, x + w, y + h, a["category_id"]))

    def __len__(self):
        return len(self.data["images"])

    def __getitem__(self, i):
        rec = self.data["images"][i]
        img = cv2.imread(
            str(
                image_path(
                    "data/ruod/" + self.split + "/" + rec["file_name"], self.folder
                )
            )
        )
        h, w = img.shape[:2]
        x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
        a = torch.tensor(self.ann[rec["id"]], dtype=torch.float32).reshape(-1, 5)
        box = a[:, :4].clone()
        box[:, 0::2] *= w / rec["width"]
        box[:, 1::2] *= h / rec["height"]
        if self.train and torch.rand(()) < 0.5:
            x = x.flip(2)
            box[:, 0::2] = w - box[:, [2, 0]]
        return x, dict(boxes=box, labels=a[:, 4].long()), rec


def detector(init):
    net = fasterrcnn_resnet50_fpn_v2(
        weights=None,
        weights_backbone=None,
        min_size=416,
        max_size=640,
        rpn_pre_nms_top_n_train=800,
        rpn_post_nms_top_n_train=400,
        rpn_pre_nms_top_n_test=500,
        rpn_post_nms_top_n_test=300,
        box_batch_size_per_image=256,
        box_score_thresh=0.01,
    )
    if init:
        net.load_state_dict(
            torch.load("weights/detector.pth", map_location="cpu", weights_only=True)
        )
    net.roi_heads.box_predictor = FastRCNNPredictor(
        net.roi_heads.box_predictor.cls_score.in_features, 11
    )
    for name, p in net.backbone.body.named_parameters():
        if name.startswith(("conv1", "bn1", "layer1")):
            p.requires_grad_(False)
    return net.cuda()


def collate(batch):
    return list(zip(*batch))


def detection_loader(split, folder, batch, train=False):
    ds = DetectionSet(split, folder, train)
    return DataLoader(
        ds,
        batch_size=batch,
        shuffle=train,
        collate_fn=collate,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        drop_last=train,
    )


def train_detection(a):
    net = detector(True)
    net.transform.min_size = (448, 512, 576) if a.seed == 1 else (512, 576, 640)
    net.transform.max_size = 896
    print(len(allowed("ruod")), net.transform.min_size)
    loader = detection_loader("train", "original", a.batch, True)
    opt = torch.optim.SGD(
        [p for p in net.parameters() if p.requires_grad],
        lr=0.007,
        momentum=0.9,
        weight_decay=0.0001,
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        0.007,
        epochs=a.epochs,
        steps_per_epoch=len(loader),
        pct_start=0.08,
        cycle_momentum=False,
    )
    for epoch in range(a.epochs):
        start = time.time()
        net.train()
        for i, (images, targs, _) in enumerate(loader):
            images = [x.cuda(non_blocking=True).float() / 255 for x in images]
            labels = [
                {k: v.cuda(non_blocking=True) for k, v in ann.items()} for ann in targs
            ]
            if i % 3 == 1:
                images = [
                    F.interpolate(
                        F.interpolate(
                            x[None], scale_factor=0.62, mode="bilinear", antialias=True
                        ),
                        size=x.shape[-2:],
                        mode="bilinear",
                    )[0]
                    for x in images
                ]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                losses = net(images, labels)
                loss = sum(losses.values())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            schedule.step()
            if i % 100 == 0:
                print(
                    epoch + 1,
                    i,
                    len(loader),
                    float(loss),
                    round(time.time() - start, 1),
                    flush=True,
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(epoch)
        save(
            dict(model=net.state_dict(), epoch=epoch + 1), f"runs/ruod{a.seed}/model.pt"
        )


def count_match(pred, gt):
    # Proxy for RA: recall of same-class, 1:1 detections at IoU and confidence >= .5.
    keep = pred["scores"] >= 0.5
    ious = box_iou(pred["boxes"][keep], gt["boxes"])
    ious *= pred["labels"][keep, None] == gt["labels"][None]
    n = 0
    for row in ious:
        if len(row) and row.max() >= 0.5:
            n += 1
            ious[:, row.argmax()] = 0
    return n, len(gt["boxes"])


def fuse(views):
    """Class-wise voting on detections after reversing their geometric transforms."""
    boxes, labels, scores = [
        torch.cat([v[k] for v in views]) for k in ("boxes", "labels", "scores")
    ]
    if not len(boxes):
        return views[0]
    ids = batched_nms(boxes, scores, labels, 0.5)[:100]
    overlaps = box_iou(boxes[ids], boxes)
    member = (overlaps >= 0.55) & (labels[ids, None] == labels[None, :])
    weights = member * scores[None, :].square()
    fused = weights @ boxes / weights.sum(1, keepdim=True).clamp_min(1e-9)
    # Count a view at most once. Penalize detections supported by a single view.
    votes = (member * scores).split([len(v["scores"]) for v in views], dim=1)
    mean = sum(v.amax(1) for v in votes if v.shape[1]) / len(views)
    conf = 0.35 * scores[ids] + 0.65 * mean
    keep = batched_nms(fused, conf, labels[ids], 0.5)
    return {"boxes": fused[keep], "labels": labels[ids[keep]], "scores": conf[keep]}


def detect_views(net, images):
    views = [[] for _ in images]
    for short, long in [(416, 640), (544, 832)]:
        net.transform.min_size = (short,)
        net.transform.max_size = long
        for flip in [False, True]:
            pred = net([x.flip(2) for x in images] if flip else images)
            for x, r, parts in zip(images, pred, views):
                if flip:
                    r["boxes"][:, 0::2] = x.shape[2] - r["boxes"][:, [2, 0]]
                parts.append(r)
    return [fuse(parts) for parts in views]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=10)
    a = parser.parse_args()
    setup(a.seed)
    train_detection(a)
