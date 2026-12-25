"""Losslessly transcode saved GPU-node streams to the portable entropy format."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from .codec import Codec, parse
from .protocol import target, within_budget


def main(a):
    model = Codec(f"runs/mix{a.rate}/model.pt", "cpu")
    t = time.time()
    rows = []
    for group in ("mix", "guided"):
        key = f"{group}{a.rate}"
        for task in (
            ["usod"]
            if a.sal
            else (["suim", "usod", "ruod"] if group == "mix" else ["suim"])
        ):
            if a.sal and group == "mix":
                continue
            src = Path("runs") / key / task
            dst = Path("portable") / key / task
            dst.mkdir(parents=True, exist_ok=True)
            items = sorted(src.glob("*.hpe"))[a.rank :: a.world]
            for path in items:
                before = path.read_bytes()
                raw = model.portable(before)
                _, hw, _, _, _ = parse(raw)
                cap = target(task, a.rate)["bpp"]
                assert within_budget(len(raw), hw[0] * hw[1], cap), (
                    path,
                    len(raw),
                    len(before),
                    hw,
                )
                (dst / path.name).write_bytes(raw)
                rows.append(
                    [
                        key,
                        task,
                        path.stem,
                        len(before),
                        len(raw),
                        hashlib.sha256(raw).hexdigest(),
                    ]
                )
                if len(rows) % 200 == 0 or len(rows) == 1:
                    print(a.rate, a.rank, len(rows), time.time() - t, path)
    name = f"{a.rate}_{a.rank}_{'sal' if a.sal else 'base'}.json"
    Path("portable", name).write_text(json.dumps(rows))
    print(len(rows), round(time.time() - t, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rate", type=int)
    p.add_argument("rank", type=int)
    p.add_argument("--world", type=int, default=3)
    p.add_argument("--sal", action="store_true")
    main(p.parse_args())
