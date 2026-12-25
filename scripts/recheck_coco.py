"""Recompute RUOD AP from saved predictions using the original test annotations."""

import argparse
import json
from pathlib import Path

from hpe.eval_det import score
from hpe.protocol import images


def check(report):
    group = report.parent.name
    run = report.stem.removesuffix("_ruod")
    root = Path("runs", run, f"det_{group}")
    world = 1 if run.startswith(("guided", "paper", "joint")) else 2
    records = json.loads(report.read_text())
    rows = [
        r
        for rank in range(world)
        for r in json.loads((root / f"pred_{rank}_{world}.json").read_text())
    ]
    assert len(rows) == len(images("ruod"))
    assert set(r["name"] for r in rows) == set(images("ruod"))
    for split in ("full", "subset"):
        selected = set(images("ruod", split == "subset"))
        result = score([r for r in rows if r["name"] in selected])
        for key, v in records[split].items():
            assert abs(result[key] - v) < 1e-6, (report, split, key)
    print("Recomputed", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="*", type=Path)
    args = p.parse_args()
    files = args.files or sorted(Path("results").glob("*/*_ruod.json"))
    for f in files:
        if f.parent.name in ("fixed", "adapted"):
            check(f)
