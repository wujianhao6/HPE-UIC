import unittest

import numpy as np

from hpe import _arithmetic as coder


class ArithmeticTest(unittest.TestCase):
    def test_roundtrip(self):
        rng = np.random.default_rng(2026)
        meta = (
            np.array([[0, 1, 65534, 65535, 65536], [0, 4000, 65536, 0, 0]]),
            np.array([5, 3]),
            np.array([-1, 0]),
        )
        for n in (1, 40, 10000, 100000):
            idx = rng.integers(0, 2, n)
            for x in (
                rng.integers(-32768, 32768, n),
                rng.integers(-1, 2, n),
                np.zeros(n),
            ):
                b = coder.encode(x, idx, *meta)
                self.assertTrue(len(b))
                np.testing.assert_array_equal(x, coder.decode(b, idx, *meta))
