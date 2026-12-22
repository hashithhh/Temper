import unittest
from analysis.passk import *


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

    def test_paired_contrasts(self):
        sample = {m: {s: {str(i): [0] * 16 for i in range(24)}
                      for s in (17, 42, 91)} for m in ("base", "grpo", "sft")}
        for s in sample["grpo"]:
            for i in range(24):
                sample["grpo"][s][str(i)][0] = 1
        result = paired(sample)
        self.assertEqual(result["grpo-sft"]["1"]["ci95"], [1/16, 1/16])
        self.assertEqual(result["grpo-base"]["16"]["mean"], 1)
        self.assertEqual(result["sft-base"]["4"]["ci95"], [0, 0])
        sample["grpo"][42]["0"] = [0]*16
        sample["sft"][42]["0"] = [1]*16
        row = paired(sample)["grpo-sft"]["1"]
        self.assertEqual(row["regressed"], ["0"])
        self.assertAlmostEqual(row["per_seed"]["42"], (23/16 - 1)/24)
        for invalid in ([1]*15, [2]*16, [0.5]*16):
            sample["base"][17]["0"] = invalid
            with self.assertRaises(ValueError):
                paired(sample)
        del sample["base"][17]
        with self.assertRaises(ValueError):
            paired(sample)
