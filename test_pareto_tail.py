"""Tests for the E5.1 weight diagnostic. Uses no trained model or bank."""
import importlib.util
import math
import unittest

import numpy as np

from pareto_tail import pareto_k


class ParetoTailTests(unittest.TestCase):
    def test_known_pareto_quantiles(self):
        # If U ~ Uniform(0,1), then W = U**(-k) has tail index k.
        u = (np.arange(16384) + 0.5) / 16384
        for shape in (0.2, 0.5, 0.8, 1.2):
            self.assertAlmostEqual(pareto_k(-shape * np.log(u)), shape, delta=0.05)

    def test_iid_pareto(self):
        rng = np.random.default_rng(615)
        for shape in (0.2, 0.8):
            estimates = [pareto_k(rng.exponential(shape, 16384)) for _ in range(40)]
            self.assertAlmostEqual(np.mean(estimates), shape, delta=0.06)

    def test_shift_order_and_input_preservation(self):
        x = np.random.default_rng(700).normal(size=512)
        original = x.copy()
        k = pareto_k(x)
        np.testing.assert_array_equal(x, original)
        self.assertTrue(math.isfinite(k))
        self.assertAlmostEqual(k, pareto_k(1500 + x[::-1]), places=10)
        self.assertAlmostEqual(k, pareto_k(x - 2500), places=10)

    def test_unfit_tail(self):
        for x in (np.ones(1000), np.arange(20), [0] * 508 + [1, 2, 3, 4]):
            self.assertEqual(pareto_k(x), math.inf)
        for x in ([], [0., float("nan")], [float("inf")], [[1, 2], [3, 4]]):
            with self.assertRaises(ValueError):
                pareto_k(x)

    @unittest.skipUnless(importlib.util.find_spec("arviz"), "ArviZ optional")
    def test_arviz_if_installed(self):
        from arviz import psislw

        rng = np.random.default_rng(203)
        for n in (512, 1024, 2048, 4096, 8192, 16384):
            x = rng.standard_normal(n) * 2
            _, expected = psislw(x.copy(), reff=1)
            self.assertAlmostEqual(pareto_k(x), float(expected), places=9)


if __name__ == "__main__":
    unittest.main()
