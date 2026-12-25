import unittest
from pathlib import Path

import numpy as np
import torch

from hpe.data import CLASSES, allowed
from hpe.metrics import reduce_seg, seg_scores
from hpe.net import ATFM, SLICES, Conditional, transmission
from hpe.protocol import SIZES, TASKS, images, target


class ProtocolTest(unittest.TestCase):
    def test_lists(self):
        import json

        reference = json.loads(Path("docs/test_lists.json").read_text())
        for task in TASKS:
            full = reference[task]
            short = full[: SIZES[task][0]]
            if Path("results/test_lists.json").exists():
                self.assertEqual(images(task), full)
                self.assertEqual(images(task, True), short)
            self.assertEqual((len(short), len(full)), SIZES[task])
            self.assertEqual(len(full), len(set(full)))
        self.assertEqual(target("ruod", 16)["mAP"], 46.9)

    def test_exact_rate_boundary(self):
        from hpe.protocol import within_budget

        self.assertTrue(within_budget(5220, 480000, 0.087))
        self.assertFalse(within_budget(5221, 480000, 0.087))
        self.assertFalse(within_budget(5220, 479999, 0.087))

    def test_exclusions(self):
        if not Path("data/ruod_train_coco.json").exists():
            self.skipTest("data not prepared")
        self.assertEqual(len(allowed("suim")), 1421)
        self.assertEqual(len(allowed("ruod")), 9424)

    def test_metrics(self):
        mask = np.tile(np.array(list(CLASSES.values())), (40, 8))
        same = reduce_seg([seg_scores(mask, mask)])
        self.assertTrue(all(s == 100 for s in same.values()))
        none = reduce_seg([seg_scores(np.zeros_like(mask), mask)])
        self.assertEqual(none["mIoU"], 0)
        self.assertEqual(none["dice"], 0)

    def test_fusion_and_map(self):
        a = torch.rand(2, 192, 3, 3)
        self.assertTrue(torch.allclose(a, ATFM().eval()(a, a)))
        t = transmission(torch.rand(2, 3, 32, 48))
        self.assertEqual(t.shape, (2, 1, 32, 48))
        self.assertTrue(((t >= 0.05) & (t <= 1)).all())

    def test_group_causality(self):
        context = Conditional().eval()
        for layer in context.context:
            torch.nn.init.normal_(layer[-1].weight)
        syms = torch.randn(1, 192, 2, 4)
        s = torch.ones_like(syms)
        ref = context(s, syms)
        for i in range(len(SLICES)):
            altered = syms.clone()
            altered[:, sum(SLICES[:i]) :] += 5
            stop = sum(SLICES[: i + 1])
            torch.testing.assert_close(ref[:, :stop], context(s, altered)[:, :stop])


class RealStreamTest(unittest.TestCase):
    def test_independent_decode(self):
        import cv2

        from hpe.codec import Codec, parse, to_bgr

        if not Path("results/test_lists.json").is_file():
            self.skipTest("no dataset experiment")
        d = Path("runs/mix10")
        path = d / "suim" / (Path(images("suim")[0]).stem + ".hpe")
        portable = Path("portable") / "mix10" / "suim" / path.name
        if portable.is_file():
            path = portable
        if not (path.is_file() and (d / "model.pt").is_file()):
            self.skipTest("no recorded streams")
        codec = Codec(d / "model.pt", "cpu")
        raw = path.read_bytes()
        self.assertRaises(ValueError, parse, raw[:-1])
        self.assertRaises(ValueError, parse, raw[:-5] + bytes([raw[-5] ^ 1]) + raw[-4:])
        y = to_bgr(codec.decode(raw))
        png = d / "suim" / path.with_suffix(".png").name
        if png.exists():
            err = np.abs(y.astype("int16") - cv2.imread(str(png)))
            print("decoder CPU vs GPU, MAE/max", err.mean(), err.max())
            self.assertLess(err.mean(), 0.1)
        self.assertEqual(parse(raw)[1], y.shape[:2])
        self.assertLessEqual(len(raw) * 8, 0.054 * y.shape[0] * y.shape[1])

    def test_hpe2_encode_decode(self):
        import zlib

        from hpe.codec import CRC, HEADER, Codec, parse

        path = Path("checkpoints/hpe-uic-16.safetensors")
        if not path.exists():
            path = Path("runs/mix16/model.pt")
            if not path.exists():
                self.skipTest("no checkpoint")
        c = Codec(path, "cpu")
        y, x = torch.meshgrid(
            torch.linspace(0, 1, 195), torch.linspace(0, 1, 277), indexing="ij"
        )
        raw = c.encode(torch.stack([x, y, (x + y) / 2])[None], 0.083)
        self.assertEqual(raw[:4], b"HPE2")
        self.assertEqual(parse(raw)[1], (195, 277))
        self.assertLessEqual(len(raw) * 8, 195 * 277 * 0.083)
        image = c.decode(raw)
        self.assertTrue(torch.isfinite(image).all())
        self.assertEqual(tuple(image.shape), (1, 3, 195, 277))
        header = list(HEADER.unpack_from(raw))
        header[-2] ^= 1
        bad = HEADER.pack(*header) + raw[HEADER.size : -CRC.size]
        with self.assertRaisesRegex(ValueError, "latent CRC"):
            c.decode(bad + CRC.pack(zlib.crc32(bad)))
        header[1] = bytes(8)
        bad = HEADER.pack(*header) + raw[HEADER.size : -CRC.size]
        with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
            c.decode(bad + CRC.pack(zlib.crc32(bad)))
        with self.assertRaises(ValueError):
            c.encode(torch.ones(1, 3, 16, 16), 1e-6)
