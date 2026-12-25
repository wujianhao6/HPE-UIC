"""Optional refinement using only components of RGB predictions to prompt SAM 2.1."""

import argparse
import json
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import CLASSES, mask8, read, setup
from .dense import resize
from .eval_dense import evaluate, models, predict
from .net import load
from .protocol import ROOTS
from .refine import degrade


def components(label):
    ids = [1] if label.max() <= 1 else list(CLASSES.values())
    res = []
    for cls in ids:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            (label == cls).astype("uint8")
        )
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            if area < 80:
                continue
            region = (labels == k).astype("uint8")
            dist = cv2.distanceTransform(region, cv2.DIST_L2, 3)
            b, a = np.unravel_index(dist.argmax(), dist.shape)
            box = [
                max(0, x - 3),
                max(0, y - 3),
                min(x + w + 3, 640),
                min(y + h + 3, 480),
            ]
            res.append((area, cls, box, [a, b], region))
    return sorted(res, key=lambda r: -int(r[0]))[:8]


class Refiner:
    def __init__(self):
        from transformers import Sam2Config, Sam2Model

        cfg = read("weights/sam2/config.json")
        cfg.pop("model_type", None)
        self.sam, info = Sam2Model.from_pretrained(
            "weights/sam2",
            config=Sam2Config.from_dict(cfg),
            local_files_only=True,
            output_loading_info=True,
        )
        if info["missing_keys"] or info["mismatched_keys"]:
            raise RuntimeError(info["missing_keys"])
        self.sam.cuda().eval().requires_grad_(False)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[
            None, :, None, None
        ]
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[
            None, :, None, None
        ]
        self.weight = 0.0

    @torch.inference_mode()
    def delta(self, x, z):
        change = torch.zeros_like(z)
        labels = z.argmax(1).byte().cpu().numpy()
        for i, label in enumerate(labels):
            proposals = components(label)
            if not proposals:
                continue
            scale = torch.tensor([1024 / 640, 1024 / 480], device="cuda")
            points = (
                torch.tensor([p[3] for p in proposals], device="cuda")[None, :, None, :]
                * scale
            )
            boxes = torch.tensor([p[2] for p in proposals], device="cuda")[
                None
            ] * scale.repeat(2)
            pixels = (resize(x[i : i + 1], (1024, 1024)) - self.mean) / self.std
            with torch.autocast("cuda", torch.bfloat16):
                out = self.sam(
                    pixel_values=pixels,
                    input_boxes=boxes,
                    input_points=points,
                    multimask_output=True,
                )
            logit = resize(out.pred_masks[0].float(), (480, 640))
            base = (
                torch.from_numpy(np.stack([p[-1] for p in proposals]))
                .cuda()
                .bool()[:, None]
            )
            mask = logit > 0
            iou = (base & mask).sum((2, 3)) / (base | mask).sum((2, 3)).clamp_min(1)
            scores = out.iou_scores[0].float().clamp(0, 1)
            select = (0.67 * iou + 0.33 * scores).argmax(1)
            idx = torch.arange(len(proposals), device="cuda")
            logits = logit[idx, select]
            confidence = ((iou[idx, select] - 0.52) / 0.28).clamp(0, 1) * scores[
                idx, select
            ]
            # Restrict changes to the vicinity of accepted foreground components.
            for j, (_, k, *_) in enumerate(proposals):
                cand = logits[j]
                active = base[j, 0] | (cand > 0)
                diff = confidence[j] * cand.clamp(-8, 8)
                channel = change[i, k]
                channel.copy_(
                    torch.where(
                        active & ((channel == 0) | (diff > channel)), diff, channel
                    )
                )
        return change

    @torch.inference_mode()
    def __call__(self, x, z):
        return z + self.weight * self.delta(x, z)


def validation(task):
    if task == "suim":
        folder = Path("data/SUIM/train_val")
        for n in read("data/split.json")["val"]:
            x = cv2.resize(cv2.imread(str(folder / "images" / n)), (640, 480))
            gt = mask8(folder / "masks" / Path(n).with_suffix(".bmp"), (320, 240))
            yield x, gt
    else:
        names = read("data/usod_VAL.json")[:256]
        assert not (set(names) & set(read("data/usod_TR.json")))
        cache = Path("val256.zip")
        with zipfile.ZipFile(cache if cache.exists() else "data/usod.zip") as z:

            def get(folder, name, mode):
                return cv2.imdecode(
                    np.frombuffer(z.read(f"USOD10k/VAL/{folder}/{name}.png"), np.uint8),
                    mode,
                )

            for n in names:
                yield get("RGB", n, 1), (get("GT", n, 0) > 127).astype("uint8")


@torch.inference_mode()
def calibrate(task, refiner, nets, params):
    data = list(validation(task))
    codec = load("runs/mix10/model.pt")
    grid = [0.0, 0.10, 0.22, 0.4, 0.65, 1.0, 1.5]
    scores = {
        w: {k: [] for k in (list(CLASSES.values()) if task == "suim" else [1])}
        for w in grid
    }
    t = time.time()
    for i in range(0, len(data), 4):
        items = data[i : i + 4]
        gt = torch.from_numpy(np.stack([m for _, m in items])).cuda()
        raw = (
            torch.from_numpy(np.stack([x[:, :, ::-1] for x, _ in items]))
            .cuda()
            .permute(0, 3, 1, 2)
            .float()
            / 255
        )
        for x in (raw, degrade(codec, raw, (320, 448))):
            z = predict(nets, x)
            delta = refiner.delta(x, z)
            for weight in grid:
                pred = z + weight * delta
                lab = (
                    resize(pred, (240, 320)).argmax(1)
                    if task == "suim"
                    else (pred[:, 1] - pred[:, 0] > params["threshold"])
                )
                for k, row in scores[weight].items():
                    a, b = lab == k, gt == k
                    inter = (a & b).sum((1, 2))
                    n = b.sum((1, 2))
                    if task == "suim":
                        v = inter / (a | b).sum((1, 2)).clamp_min(1)
                        row.extend(v[n > 0].tolist())
                    else:
                        v = 1.3 * inter / (a.sum((1, 2)) + 0.3 * n).clamp_min(1)
                        row.extend(v.tolist())
        if i % 32 == 0:
            print("val", task, i, len(data), round(time.time() - t, 1))
    metric = {
        w: float(100 * np.mean([np.mean(r) for r in v.values()]))
        for w, v in scores.items()
    }
    weight = max(metric, key=metric.get)
    return dict(
        n=len(data),
        views=["clean", "mix10 simulated"],
        scores=metric,
        weight=weight,
        metric="mIoU" if task == "suim" else "F0.3 at calibrated threshold",
    )


def main(a):
    setup(657)
    task = a.task
    dst = Path("results/contour")
    dst.mkdir(parents=True, exist_ok=True)
    settings = dst / f"{task}_validation.json"
    if settings.exists() and read(settings)["weight"] == 0:
        return
    refiner = Refiner()
    paths = [f"runs/large_{task}/model.pt"] + [
        f"runs/native_{task}{k}/model.pt" for k in (1, 2)
    ]
    nets = models(task, paths)
    params = read("results/large/calibration.json") if task == "usod" else None
    if not settings.exists():
        if not a.fit:
            raise FileNotFoundError(settings)
        val = calibrate(task, refiner, nets, params)
        settings.write_text(json.dumps(val, indent=2))
    refiner.weight = read(settings)["weight"]
    print("validation", read(settings))
    if not refiner.weight:
        return
    for run in a.runs:
        name = dst / f"{run}_{task}.json"
        if name.exists():
            continue
        src = ROOTS[task] if run == "original" else Path("runs") / run / task
        record = evaluate(nets, task, src, params, 4, refine=refiner)
        record["sam_weight"] = refiner.weight
        name.write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["suim", "usod"])
    p.add_argument("runs", nargs="*")
    p.add_argument("--fit", action="store_true")
    main(p.parse_args())
