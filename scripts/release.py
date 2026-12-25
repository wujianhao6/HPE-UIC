"""Package the reproducible code and records or the trained experiment on the training host."""

import argparse
import hashlib
import zipfile
from pathlib import Path


def paths(extra, compact):
    yield Path("README.md")
    yield Path("requirements.txt")
    yield Path("requirements-train.txt")
    for folder in ("docs", "assets"):
        yield from (p for p in Path(folder).iterdir() if p.is_file())
    for d in ("hpe", "scripts", "tests"):
        yield from (
            p
            for p in Path(d).iterdir()
            if p.suffix in {".py", ".sh", ".cpp", ".sha256"}
        )
    for p in Path("results").rglob("*"):
        if p.suffix in {".md", ".json", ".log", ".exit"} and not (
            Path("logs").exists() and p.parent.name == "logs"
        ):
            yield p
    if Path("logs").exists():
        yield from (p for p in Path("logs").iterdir() if p.suffix in {".exit", ".log"})
    if compact or extra:
        for rate in (10, 16, 32):
            yield Path(f"runs/mix{rate}/model.pt")
        yield from Path("portable").glob("*/*/*.hpe")
        if compact:
            for rate in (10, 16, 32):
                for group in ("joint", "paper"):
                    if Path(f"portable/{group}{rate}").exists():
                        yield Path(f"runs/{group}{rate}/model.pt")
            for rate in (75, 150):
                p = Path(f"runs/paper{rate}/model.pt")
                if p.is_file():
                    yield p
            yield from Path("results/artifacts").glob("*.png")
    if extra:
        for p in ["weights/mbt.pth.tar", "weights/vgg.pt", "runs/prior.pt"]:
            yield Path(p)
        for rate in (10, 16, 32):
            yield Path(f"runs/mix{rate}/model.pt")
            for task in ("suim", "ruod", "usod"):
                yield from Path(f"runs/mix{rate}/{task}").glob("*.hpe")
            for prefix in ("guided", "balanced", "search"):
                for task in ("suim", "usod", "ruod"):
                    if Path(f"results/bytes/{prefix}{rate}_{task}.json").exists():
                        yield from Path(f"runs/{prefix}{rate}/{task}").glob("*.hpe")
        for name in ("suim", "usod", "native_suim", "native_usod", "ruod"):
            for i in (1, 2):
                yield Path(f"runs/{name}{i}/model.pt")
        yield from Path("runs").glob("ruod*/adapted.pt")
        yield from Path("runs").glob("large_*/model.pt")
        yield from Path("runs").glob("*/det_*/pred_*.json")
        yield from Path("portable").glob("*.json")
        for p in [
            *Path("runs").glob("paper*/model.pt"),
            *Path("runs").glob("joint*/model.pt"),
        ]:
            yield p
            for task in ("suim", "usod", "ruod"):
                if Path(f"results/bytes/{p.parent.name}_{task}.json").exists():
                    yield from (p.parent / task).glob("*.hpe")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", action="store_true")
    p.add_argument("--compact", action="store_true")
    a = p.parse_args()
    name = "hpe-experiment" if a.weights else "hpe-code-results"
    if a.compact:
        name = "hpe-portable"
    dest = Path("release", name + ".zip")
    dest.parent.mkdir(exist_ok=True)
    manifest = []
    from os import getpid

    tmp = dest.with_suffix(f".{getpid()}.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for f in sorted(set(paths(a.weights, a.compact))):
            if (
                f.parent.name == "logs"
                and f.stem == "complete"
                and f.with_suffix(".exit").read_text().strip() == "running"
            ):
                continue
            key = str(f) if f.parent.name != "logs" else "results/logs/" + f.name
            data = f.read_bytes()
            manifest.append(hashlib.sha256(data).hexdigest() + "  " + key)
            z.writestr(key, data)
        z.writestr("MANIFEST.sha256", "\n".join(manifest) + "\n")
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(dest)
    print(dest, len(manifest), dest.stat().st_size)


if __name__ == "__main__":
    main()
