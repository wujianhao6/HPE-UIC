"""Verify exported checkpoints and decode real samples on CPU."""

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from hpe.codec import Codec, to_bgr
from hpe.protocol import target, within_budget


def check_rate(rate, all_suim):
    out = Path("results/artifacts")
    records = {}
    for model, groups in {
        "mix": [
            ("mix", "suim"),
            ("guided", "suim"),
            ("balanced", "suim"),
            ("mix", "ruod"),
            ("mix", "usod"),
        ],
        "joint": [("joint", "suim"), ("search", "suim")],
        "paper": [("paper", "suim")],
    }.items():
        if model != "mix" and not Path(f"portable/{model}{rate}").exists():
            continue
        weight = Path(f"runs/{model}{rate}/model.pt")
        digest = hashlib.sha256(weight.read_bytes()).hexdigest()
        codec = Codec(weight, "cpu")
        for key, task in groups:
            drive = f"{key}{rate}"
            record = json.loads(Path(f"results/bytes/{drive}_{task}.json").read_text())
            assert record["model"] == digest
            rows = {Path(r["name"]).stem: r for r in record["rows"]}
            files = sorted(Path(f"portable/{drive}/{task}").glob("*.hpe"))
            assert len(files) == (110 if task == "suim" else 1)
            for f in files:
                row = rows[f.stem]
                original = Path("runs") / drive / task / f.name
                if key not in ("mix", "guided"):
                    assert hashlib.sha256(f.read_bytes()).hexdigest() == row["sha256"]
                if original.exists():
                    assert (
                        hashlib.sha256(original.read_bytes()).hexdigest()
                        == row["sha256"]
                    )
                assert row["bpp"] <= target(task, rate)["bpp"]
            samples = files if all_suim else files[:1]
            for f in samples:
                raw = f.read_bytes()
                row = rows[f.stem]
                assert raw[:4] == b"HPE2" and within_budget(
                    len(raw), row["pixels"], target(task, rate)["bpp"]
                )
                y = to_bgr(codec.decode(raw))
                assert y.shape[0] * y.shape[1] == row["pixels"]
            image = f"{drive}_{task}_{f.stem}.png"
            assert cv2.imwrite(str(out / image), y)
            records[image] = dict(
                model=digest,
                n_verified=len(files),
                stream=str(f),
                bpp=8 * f.stat().st_size / rows[f.stem]["pixels"],
                n_decoded=len(samples),
            )
            print(image, len(files), y.shape)
    return records


def main(all_suim, workers):
    out = Path("results/artifacts")
    out.mkdir(exist_ok=True, parents=True)
    records = {}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for batch in pool.map(check_rate, [10, 16, 32], [all_suim] * 3):
            records.update(batch)
    assert sum(x["n_verified"] for x in records.values()) == len(
        list(Path("portable").glob("*/*/*.hpe"))
    )
    print("Decoded", sum(x["n_decoded"] for x in records.values()))
    (out / "checked.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    p.add_argument("--workers", type=int, choices=[1, 2, 3], default=1)
    args = p.parse_args()
    main(args.all, args.workers)
