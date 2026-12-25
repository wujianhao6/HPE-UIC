"""Audit the model ID, files, and rates of the lossless HPE1 to HPE2 export."""

import hashlib
import json
from pathlib import Path

from hpe.codec import parse
from hpe.protocol import SIZES, target


def main():
    jobs = sorted(Path("portable").glob("*.json"))
    assert len(jobs) == 18, len(jobs)
    verified = {}
    for job in jobs:
        for run, task, stem, n1, n2, digest in json.loads(job.read_text()):
            group = verified.setdefault((run, task), {})
            assert stem not in group
            group[stem] = (n1, n2, digest)
    assert len(verified) == 15
    out = {}
    for (run, task), items in sorted(verified.items()):
        rate = int(run[-2:])
        before = json.loads(Path(f"results/bytes/{run}_{task}.json").read_text())
        assert len(items) == SIZES[task][1]
        bpps = []
        for row in before["rows"]:
            stem = Path(row["name"]).stem
            n1, n2, digest = items[stem]
            raw = Path("portable", run, task, stem + ".hpe").read_bytes()
            assert raw[:4] == b"HPE2" and hashlib.sha256(raw).hexdigest() == digest
            assert len(raw) == n2 and n1 == row["bytes"]
            assert parse(raw)[0].hex() == before["model"][:16]
            bpps.append(n2 * 8 / row["pixels"])
        assert max(bpps) <= target(task, rate)["bpp"]
        out[f"{run}_{task}"] = dict(
            n=len(bpps),
            bpp=sum(bpps) / len(bpps),
            max_bpp=max(bpps),
            before=before["full"]["bpp"],
        )
    n = sum(r["n"] for r in out.values())
    assert n == 19416
    print("Verified portable files", n)
    Path("results/portable.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
