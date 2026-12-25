"""Checks that work without downloading any training data."""

import hashlib
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from hpe.codec import Codec, parse, to_bgr
from hpe.protocol import RATES, checkpoint, target, within_budget


@unittest.skipUnless(Path("checkpoints/SHA256SUMS").is_file(), "no release files")
class ReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_checkpoint_hashes(self):
        entries = Path("checkpoints/SHA256SUMS").read_text().splitlines()
        expected = {Path(path): sha for sha, path in (s.split() for s in entries)}
        self.assertEqual(set(expected), {checkpoint("released", r) for r in RATES})
        for path, sha in expected.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), sha)

    def test_examples(self):
        original = cv2.imread("examples/reef.png")
        h, w = original.shape[:2]
        for rate in RATES:
            with self.subTest(rate=rate):
                model = Codec(checkpoint("released", rate), "cpu")
                stem = Path(f"examples/reef-{rate}")
                raw = stem.with_suffix(".hpe").read_bytes()
                self.assertEqual(raw[:4], b"HPE2")
                self.assertEqual(parse(raw)[:2], (model.tag, (h, w)))
                self.assertTrue(
                    within_budget(len(raw), h * w, target("suim", rate)["bpp"])
                )
                y = to_bgr(model.decode(raw))
                ref = cv2.imread(str(stem.with_suffix(".png")))
                self.assertEqual(original.shape, y.shape)
                self.assertLess(np.abs(y.astype("int16") - ref).mean(), 0.1)
