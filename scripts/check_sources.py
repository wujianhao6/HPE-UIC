"""Make source fingerprints on the archive host and check the actual test files on the training host."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def detection(blob):
    data = json.loads(blob)
    # Split preparation reorders image records. Compare all annotation values.
    for k in ("images", "annotations", "categories"):
        data[k].sort(key=lambda x: x["id"])
    return digest(json.dumps(data, sort_keys=True).encode())


root = Path("results")
path = root / "test_fingerprints.json"


def make():
    order = json.loads((root / "test_lists.json").read_text())
    hashes = {}
    with ZipFile("data/suim.zip") as z:
        for name in order["suim"]:
            for p in ("TEST/images/" + name, "TEST/masks/" + Path(name).stem + ".bmp"):
                hashes["data/SUIM/" + p] = digest(z.read(p))
    with ZipFile("data/usod.zip") as z:
        for name in order["usod"]:
            for folder, key in (("RGB", ""), ("GT/GT/GT", "masks/")):
                hashes["data/usod/test/" + key + name] = digest(
                    z.read(f"USOD10k/TE/{folder}/{name}")
                )
    with ZipFile("data/ruod.zip") as z:
        hashes["data/ruod_test_coco.json"] = detection(
            z.read("RUOD_ANN/instances_test.json")
        )
        for name in order["ruod"]:
            hashes["data/ruod/test/" + name] = digest(z.read(f"RUOD_pic/test/{name}"))
    assert len(hashes) == 6473
    path.write_text(json.dumps(hashes, indent=2))
    print("Source fingerprints", len(hashes), digest(path.read_bytes()))


def check():
    hashes = json.loads(path.read_text())
    assert len(hashes) == 6473
    for name, expected in hashes.items():
        raw = Path(name).read_bytes()
        actual = detection(raw) if name.endswith(".json") else digest(raw)
        if actual != expected:
            raise ValueError(name)
    summary = dict(
        files=len(hashes),
        images=5336,
        segmentation_masks=1136,
        annotation_files=1,
        manifest_sha256=digest(path.read_bytes()),
    )
    print("Verified", summary)
    (root / "test_files_verified.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--make", action="store_true")
    if p.parse_args().make:
        make()
    else:
        check()
