import unittest
from passk import *


class Hand(unittest.TestCase):
    def test_counts(self):
        for n, c, k, want in [
            (4, 2, 2, 5 / 6),
            (5, 1, 2, 2 / 5),
            (4, 0, 4, 0),
            (4, 1, 4, 1),
            (8, 3, 1, 3 / 8),
        ]:
            self.assertAlmostEqual(estimate(n, c, k), want)
        for args in [(0, 0, 1), (2, 3, 1), (2, 0, 3), (2, 1, 0)]:
            with self.assertRaises(ValueError):
                estimate(*args)

    def test_problems(self):
        self.assertEqual(interval([0, 1]), dict(mean=0.5, ci95=[0, 1]))
        self.assertEqual(interval([0.25] * 3), dict(mean=0.25, ci95=[0.25, 0.25]))
        z = stats({"m": {1: {"a": [1], "b": [0, 0]}, 2: {"a": [0], "b": [1, 1]}}})
        self.assertEqual(z["m"]["1"]["ci95"], [0.5, 0.5])
        self.assertEqual(z["m"]["4"], "not run")
