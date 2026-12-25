"""Verify the symbol CRC on every exported SUIM stream, without GPU kernels."""

import sys
import time
from pathlib import Path

from hpe.codec import Codec

rate = int(sys.argv[1])
codec = Codec(f"runs/mix{rate}/model.pt", "cpu")
t = time.time()
n = 0
groups = sys.argv[2:] or ["mix", "guided"]
for group in groups:
    files = sorted(Path(f"portable/{group}{rate}/suim").glob("*.hpe"))
    assert len(files) == 110
    for f in files:
        raw = f.read_bytes()
        assert raw[:4] == b"HPE2"
        codec.unpack(raw)
        n += 1
print(rate, groups, n, time.time() - t)
