"""Prepare training images at native size and preserve binary GT losslessly."""

import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def main():
    cv2.setNumThreads(0)
    with (
        zipfile.ZipFile("data/usod.zip") as z,
        zipfile.ZipFile("native.zip", "w") as out,
    ):

        def convert(n):
            raw = z.read(n)
            if "/GT/" in n:
                return "masks/" + Path(n).name, raw
            rgb = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
            assert rgb.shape == (480, 640, 3)
            ok, b = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 97])
            assert ok
            return Path(n).stem + ".jpg", b.tobytes()

        files = [
            n
            for n in z.namelist()
            if "/TR/" in n and ("/GT/" in n or "/RGB/" in n) and n.endswith(".png")
        ]
        assert len(files) == 7178 * 2
        with ThreadPoolExecutor(8) as pool:
            for name, data in pool.map(convert, sorted(files)):
                out.writestr(name, data)


if __name__ == "__main__":
    main()
