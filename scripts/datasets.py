"""Build reproducible public proxies from unmodified Kaggle archives, never sample from train for test."""

import argparse
import collections
import hashlib
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

root = Path("data")
cv2.setNumThreads(0)


def order(files):
    return sorted(
        files,
        key=lambda p: hashlib.sha256(("vq-uic-2026/" + Path(p).name).encode()).digest(),
    )


def prepare(name):
    archive = zipfile.ZipFile(root / (name + ".zip"))
    files = archive.namelist()
    queue = []
    if name == "ruod":
        for split in ["train", "test"]:
            data = json.loads(archive.read("RUOD_ANN/instances_" + split + ".json"))
            images = {x["file_name"]: x for x in data["images"]}
            names = order(images)

            print(split, len(names), flush=True)
            ids = {images[n]["id"] for n in names}
            data["annotations"] = [
                a for a in data["annotations"] if a["image_id"] in ids
            ]
            data["images"] = [images[n] for n in names]
            annotation = root / f"ruod_{split}_coco.json"
            annotation.write_text(json.dumps(data))
            pairs = []
            for n in names:
                dest = root / "ruod" / split / n
                pairs.append([str(dest), str(annotation)])
                if split == "train" and args.test_only:
                    continue
                queue.append((f"RUOD_pic/{split}/" + n, dest, split == "train", False))
            (root / f"ruod_{split}.json").write_text(json.dumps(pairs))
    else:
        print(collections.Counter(str(Path(f).parent) for f in files))
        for split in ["train", "test"]:

            def select(t, split=split):
                return {
                    Path(f).stem: f
                    for f in files
                    if ("/TE/" in f) == (split == "test")
                    and ("/" + t + "/") in f
                    and Path(f).suffix.lower() in (".jpg", ".png", ".jpeg")
                }

            images, labels = select("RGB"), select("GT")
            assert set(images) == set(labels), (len(images), len(labels))
            names = order(images)

            print(split, len(names), flush=True)
            if split == "train":
                for sub in ["TR", "VAL"]:
                    (root / f"usod_{sub}.json").write_text(
                        json.dumps([n for n in names if "/" + sub + "/" in images[n]])
                    )
            pairs = []
            for n in names:
                img = root / "usod" / split / Path(images[n]).name
                gt = root / "usod" / split / "masks" / (n + ".png")
                pairs.append([str(img), str(gt)])
                if split == "train" and args.test_only:
                    continue
                queue.extend(
                    [
                        (images[n], img, split == "train", False),
                        (labels[n], gt, split == "train", True),
                    ]
                )
            (root / f"usod_{split}.json").write_text(json.dumps(pairs))

    def write(job):
        src, dest, small, mask = job
        dest.parent.mkdir(parents=True, exist_ok=True)
        raw = archive.read(src)
        if not small:
            dest.write_bytes(raw)
            return
        x = cv2.imdecode(np.frombuffer(raw, np.uint8), 0 if mask else 1)
        if x is None:
            raise ValueError(src)
        if name == "ruod":
            h, w = x.shape[:2]
            scale = min(1.0, 640 / max(w, h))
            size = (round(w * scale), round(h * scale))
        else:
            size = (320, 320)
        x = cv2.resize(
            x, size, interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_AREA
        )
        if mask:
            x = (x >= 128).astype("uint8") * 255
        opts = [cv2.IMWRITE_JPEG_QUALITY, 92] if dest.suffix.lower() == ".jpg" else []
        if not cv2.imwrite(str(dest), x, opts):
            raise OSError(dest)

    with ThreadPoolExecutor(10) as pool:
        list(pool.map(write, queue))
    a, b = [
        json.loads((root / f"{name}_{s}.json").read_text()) for s in ["train", "test"]
    ]
    assert len(b) == (4200 if name == "ruod" else 1026)
    assert not ({Path(x).stem for x, _ in a} & {Path(x).stem for x, _ in b})
    print("complete", name, len(a), len(b))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["ruod", "usod"])
    p.add_argument("--test-only", action="store_true")
    args = p.parse_args()
    prepare(args.name)
