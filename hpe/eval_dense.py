"""DINOv2 ensemble evaluation on decoded RGB, with held-out USOD calibration."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .data import CLASSES, mask8, read, setup
from .dense import Dense, resize
from .metrics import reduce_seg, seg_scores
from .protocol import RATES, ROOTS, SIZES, images


def models(task, paths=None):
    nets = []
    for p in paths or [f"runs/{task}{i}/model.pt" for i in (1, 2)]:
        cp = torch.load(p, map_location="cpu", weights_only=True)
        assert cp["task"] == task
        if cp.get("arch") == "large":
            from .large import Large

            net = Large(task)
        else:
            net = Dense(task)
        net.load_state_dict(cp["model"])
        nets.append(net.cuda().requires_grad_(False).eval())
        print(p, cp["epoch"])
    return nets


@torch.inference_mode()
def predict(nets, x):
    preds = []
    for hw in [(294, 392), (378, 504), (462, 616)]:
        z = resize(x, hw)
        with torch.autocast("cuda", torch.bfloat16):
            pred = sum(net(torch.cat([z, z.flip(3)])) for net in nets) / len(nets)
        f, g = pred.chunk(2)
        preds.append(resize((f + g.flip(3)) * 0.5, x.shape[-2:]))
    return torch.stack(preds).mean(0)


def batches(nets, items, batch, refine=None):
    for i in range(0, len(items), batch):
        sub = items[i : i + batch]
        rgb = np.stack(
            [cv2.resize(cv2.imread(str(p)), (640, 480))[:, :, ::-1] for p, _ in sub]
        )
        x = torch.from_numpy(rgb).cuda().permute(0, 3, 1, 2).float() / 255
        logits = predict(nets, x)
        if refine is not None:
            logits = refine(x, logits)
        yield sub, logits


def fit_thresholds(positive, negative, edges):
    # Foreground and background logit histograms yield TP/FP for each cut.
    # Quantized sigmoid maps have 255 nonzero thresholds. Match py_sod_metrics'
    # mean of the per-image F curves, for beta squared = 0.3.
    gt = positive.sum(1, keepdims=True)
    tp = positive[:, ::-1].cumsum(1)[:, ::-1]
    fp = negative[:, ::-1].cumsum(1)[:, ::-1]
    mean = (1.3 * tp / np.maximum(0.3 * gt + tp + fp, 1e-9)).mean(0)
    p = (np.arange(1, 256) - 0.5) / 255
    cuts = np.log(p / (1 - p))
    grid = []
    for slope in [1, 2, 4, 8, 16]:
        for threshold in np.arange(-4, 4.01, 0.125):
            # Piecewise constant approximation to the validation F curve.
            ids = np.searchsorted(edges[:-1], threshold + cuts / slope).clip(
                0, len(mean) - 1
            )
            score = float(100 * (mean[ids].sum() + mean[0]) / 256)
            grid.append(
                {
                    "slope": slope,
                    "threshold": float(threshold),
                    "val_mean_F_estimate": score,
                }
            )
    return max(grid, key=lambda x: x["val_mean_F_estimate"])


def calibrate(nets, batch):
    ids = set(read("data/usod_VAL.json"))
    assert len(ids) == 2051 and not (ids & set(read("data/usod_TR.json")))
    items = [(p, m) for p, m in read("data/usod_train.json") if Path(p).stem in ids]
    assert len(items) == len(ids)
    hist = []
    for sub, logits in batches(nets, items, batch):
        for (_, m), z in zip(sub, (logits[:, 1] - logits[:, 0]).cpu().numpy()):
            gt = cv2.imread(m, 0)
            z = cv2.resize(z, gt.shape[::-1])
            bins = np.floor((z + 16) * 64).astype(np.int32).clip(0, 2047)
            counts = np.bincount((bins + 2048 * (gt > 127)).ravel(), minlength=4096)
            hist.append(counts.reshape(2, 2048))
        if len(hist) % 200 == 0:
            print("VAL", len(hist))
    h = np.stack(hist)
    return dict(
        source="USOD10K VAL",
        n=len(items),
        **fit_thresholds(h[:, 1], h[:, 0], np.linspace(-16, 16, 2049)),
    )


def stats(task, rows):
    if task == "suim":
        metrics = reduce_seg([r["seg"] for r in rows])
        cm = np.array([r["cm"] for r in rows]).sum(0)
        iou = cm.diagonal() / np.maximum(1, cm.sum(0) + cm.sum(1) - cm.diagonal())
        metrics["global_mIoU"] = float(
            np.mean([iou[i] * 100 for i in CLASSES.values()])
        )
        metrics["global_classes"] = {k: iou[i] * 100 for k, i in CLASSES.items()}
    else:
        curves = np.array([r["curve"] for r in rows])
        metrics = dict(
            S_alpha=100 * float(np.mean([r["S"] for r in rows])),
            F_beta_mean=100 * float(curves.mean()),
            F_beta_max=100 * float(curves.mean(0).max()),
            F_beta_adaptive=100 * float(np.mean([r["adp"] for r in rows])),
        )
    return dict(n=len(rows), **metrics)


def evaluate(nets, task, src, params, batch, refine=None):
    if task == "suim":
        items = [
            (
                src / Path(n).with_suffix(".png") if src != ROOTS[task] else src / n,
                ROOTS[task].parent / "masks" / Path(n).with_suffix(".bmp"),
            )
            for n in images(task)
        ]
    else:
        from py_sod_metrics import Fmeasure, Smeasure

        masks = {Path(p).name: m for p, m in read("data/usod_test.json")}
        items = [(src / n, masks[n]) for n in images(task)]
    rows = []
    for sub, logits in batches(nets, items, batch, refine):
        if task == "suim":
            labels = resize(logits, (240, 320)).argmax(1).byte().cpu().numpy()
            for (p, m), lab in zip(sub, labels):
                gt = mask8(m, (320, 240))
                cm = np.bincount((gt * 8 + lab).ravel(), minlength=64).reshape(8, 8)
                rows.append(dict(name=p.stem, seg=seg_scores(lab, gt), cm=cm.tolist()))
        else:
            logit = (logits[:, 1] - logits[:, 0] - params["threshold"]) * params[
                "slope"
            ]
            probs = (logit.sigmoid() * 255).round().byte().cpu().numpy()
            for (p, m), pred in zip(sub, probs):
                gt = cv2.imread(m, 0)
                assert gt.shape == pred.shape
                fm, sm = Fmeasure(beta=0.3), Smeasure(alpha=0.5)
                sm.step(pred, gt)
                fm.step(pred, gt)
                f = fm.get_results()["fm"]
                rows.append(
                    dict(
                        name=p.stem,
                        S=float(sm.get_results()["sm"]),
                        curve=f["curve"].tolist(),
                        adp=float(f["adp"]),
                    )
                )
    n, full = SIZES[task]
    assert len(rows) == full
    report = dict(full=stats(task, rows), subset=stats(task, rows[:n]))
    for r in rows:
        if "curve" in r:
            r["meanF"] = float(np.mean(r.pop("curve")))
    print(src, report)
    return dict(**report, rows=rows, calibration=params)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["suim", "usod"])
    p.add_argument("runs", nargs="*", default=["original"] + [f"mix{k}" for k in RATES])
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--group", default="fixed")
    p.add_argument("--models", nargs="+")
    a = p.parse_args()
    setup(2026)
    nets = models(a.task, a.models)
    out = Path("results") / a.group
    out.mkdir(parents=True, exist_ok=True)
    params = None
    if a.task == "usod":
        dest = out / "calibration.json"
        if not dest.exists():
            dest.write_text(json.dumps(calibrate(nets, a.batch), indent=2))
        params = read(dest)
        print(params)
    for run in a.runs:
        src = ROOTS[a.task] if run == "original" else Path("runs") / run / a.task
        report = evaluate(nets, a.task, src, params, a.batch)
        (out / f"{run}_{a.task}.json").write_text(json.dumps(report, indent=2))
