"""Audit every completed evaluation. Require complete stages when specified."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from hpe.data import CLASSES
from hpe.metrics import reduce_seg
from hpe.protocol import RATES, SIZES, TASKS, images, target, within_budget


def read(path):
    return json.loads(path.read_text())


def close(a, b, k):
    if not np.isclose(a, b, rtol=0, atol=1e-6):
        raise ValueError((k, a, b))


def verify_scores(d, order, task):
    byid = {Path(r["name"]).stem: r for r in d["rows"]}
    assert set(byid) == set(order) and len(d["rows"]) == len(order)
    for split, n in zip(("subset", "full"), SIZES[task]):
        selected = [byid[k] for k in order[:n]]
        a = d[split]
        assert a["n"] == n
        if task == "suim":
            vals = reduce_seg([r["seg"] for r in selected])
            cm = np.array([r["cm"] for r in selected]).sum(axis=0)
            iou = (
                100
                * cm.diagonal()
                / np.maximum(1, cm.sum(0) + cm.sum(1) - cm.diagonal())
            )
            vals["global_mIoU"] = np.mean([iou[i] for i in CLASSES.values()])
            for k, i in CLASSES.items():
                close(iou[i], a["global_classes"][k], k)
        elif task == "ruod":
            tp = sum(r["tp"] for r in selected)
            gt = sum(r["gt"] for r in selected)
            vals = {"RA_proxy": 100 * tp / gt, "hits": tp, "objects": gt}
            assert 0 <= a["mAP"] <= a["AP50"] <= 100
        else:
            vals = {
                "S_alpha": 100 * np.mean([r["S"] for r in selected]),
                "F_beta_mean": 100 * np.mean([r["meanF"] for r in selected]),
                "F_beta_adaptive": 100 * np.mean([r["adp"] for r in selected]),
            }
            assert a["F_beta_mean"] <= a["F_beta_max"] + 1e-7 <= 100.000001
        for k, v in vals.items():
            close(v, a[k], k)


def verify_audit(path, order, task, rate):
    audit = read(path)
    rows = audit["rows"]
    cap = target(task, rate)["bpp"]
    assert [Path(r["name"]).stem for r in rows] == order
    for r in rows:
        assert within_budget(r["bytes"], r["pixels"], cap)
        close(r["bytes"] * 8 / r["pixels"], r["bpp"], "bpp")
    for split, n in zip(("subset", "full"), SIZES[task]):
        assert audit[split]["n"] == n and audit[split]["n_exceeded"] == 0
        bpp = [r["bpp"] for r in rows[:n]]
        close(max(bpp), audit[split]["max_bpp"], "max bpp")
        close(np.mean(bpp), audit[split]["bpp"], "mean bpp")
        close(
            8 * sum(r["bytes"] for r in rows[:n]) / sum(r["pixels"] for r in rows[:n]),
            audit[split]["weighted_bpp"],
            "weighted bpp",
        )
    return audit["model"]


def check(args):
    count = 0
    streams = 0
    summary = read(Path("results/summary.json"))
    digests = {}
    for task in TASKS:
        order = [Path(n).stem for n in images(task)]
        required = {"original", *[f"mix{k}" for k in RATES]}
        if (
            task == "suim"
            or (task == "usod" and args.all)
            or (task == "ruod" and args.det_guided)
        ):
            required.update(f"guided{k}" for k in RATES)
        if task != "ruod" and args.extended:
            required.update(f"balanced{k}" for k in RATES)
        if args.joint:
            required.update(f"joint{k}" for k in RATES)
        if args.search and task != "ruod":
            required.update(f"search{k}" for k in RATES)
        if args.paper:
            required.update(f"paper{k}" for k in RATES)
        for prefix in (
            "original",
            "mix",
            "guided",
            "balanced",
            "joint",
            "search",
            "paper",
        ):
            if task == "ruod" and prefix in ("balanced", "search"):
                continue
            for rate in [None] if prefix == "original" else RATES:
                run = prefix + str(rate or "")
                name = f"{run}_{task}.json"
                audit = Path("results/bytes") / name
                if rate and audit.is_file():
                    tag = verify_audit(audit, order, task, rate)
                    model = run if prefix in ("paper", "joint") else f"mix{rate}"
                    if prefix == "search":
                        model = f"joint{rate}"
                    assert digests.setdefault(model, tag) == tag
                    streams += len(order)
                elif rate and run in required:
                    raise FileNotFoundError(audit)
                groups = {"fixed"}
                if task != "ruod":
                    if prefix == "search":
                        groups.add("large")
                    else:
                        groups.add("native")
                    if task == "suim" and prefix not in (
                        "paper",
                        "balanced",
                        "joint",
                        "search",
                    ):
                        groups.add("calibrated")
                    if args.extended and prefix not in ("paper", "joint"):
                        groups.add("large")
                elif args.all and prefix != "paper":
                    groups.add("adapted")
                if (
                    task != "ruod"
                    and args.contour
                    and prefix in ("original", "mix", "balanced", "search")
                ):
                    calibration = read(
                        Path("results/contour") / f"{task}_validation.json"
                    )
                    if calibration["weight"] > 0:
                        groups.add("contour")
                for group in (
                    "fixed",
                    "native",
                    "adapted",
                    "calibrated",
                    "large",
                    "contour",
                ):
                    report = Path("results") / group / name
                    if not report.exists():
                        if run in required and group in groups:
                            raise FileNotFoundError(report)
                        continue
                    assert rate is None or audit.exists()
                    d = read(report)
                    verify_scores(d, order, task)
                    for split in ("full", "subset"):
                        row = summary[split][task][f"{run}_{group}"]
                        assert all(row[k] == v for k, v in d[split].items()), report
                    count += 1
    print(
        "Verified reports",
        count,
        "audited streams",
        streams,
        "checkpoints",
        len(digests),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--all", action="store_true", help="Require all base and adapted evaluations"
    )
    p.add_argument(
        "--det-guided", action="store_true", help="Require detection-guided encoding"
    )
    p.add_argument(
        "--extended",
        action="store_true",
        help="Require large and second-pass experiments",
    )
    p.add_argument(
        "--paper", action="store_true", help="Require three long-schedule evaluations"
    )
    p.add_argument(
        "--contour",
        action="store_true",
        help="Require validation gate and any accepted tests",
    )
    p.add_argument(
        "--joint", action="store_true", help="Require single-pass task-distilled codec"
    )
    p.add_argument(
        "--search", action="store_true", help="Require joint encoder optimization"
    )
    check(p.parse_args())
