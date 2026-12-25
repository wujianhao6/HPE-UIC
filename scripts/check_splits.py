"""Detect byte-identical cross-dataset leakage in the source archives."""

import json
import zipfile
from collections import defaultdict
from pathlib import Path


def images():
    for dataset in ["suim", "ruod", "usod"]:
        z = zipfile.ZipFile("data/" + dataset + ".zip")
        for f in z.infolist():
            p = f.filename
            if dataset == "suim" and "/images/" in p:
                test = p.startswith("TEST/")
            elif dataset == "ruod" and p.startswith("RUOD_pic/"):
                test = "/test/" in p
            elif dataset == "usod" and "/RGB/" in p:
                test = "/TE/" in p
            else:
                continue
            yield z, f, test


a = defaultdict(list)
test = []
for z, f, flag in images():
    if flag:
        test.append((z, f))
    else:
        a[(f.file_size, f.CRC)].append((z, f))
overlap = []
for archive, item in test:
    for other, record in a[(item.file_size, item.CRC)]:
        if archive.read(item) == other.read(record):
            overlap.append([item.filename, record.filename])
report = dict(
    test=len(test), training=sum(map(len, a.values())), exact_overlaps=overlap
)
Path("results").mkdir(exist_ok=True)
Path("results/overlap.json").write_text(json.dumps(report, indent=2))
print(report["test"], report["training"], len(overlap), overlap[:4])
