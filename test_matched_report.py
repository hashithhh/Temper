"""Fixtures are generated only inside a temporary directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from matched_report import ARMS, SEEDS, describe, contrast, plot, write, stats, paired, hashlib


class Reporting(unittest.TestCase):
    def test_overlap(self):
        v = contrast({"x":1,"y":0,"z":1}, {"x":0,"y":1,"z":1})
        self.assertEqual((v["improved"],v["regressed"],v["both"]), (["x"],["y"],["z"]))
        self.assertEqual(v["mean"], 0)
        with self.assertRaises(ValueError):
            contrast({"x":0}, {"y":0})

    def test_whole_report(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            samples = {}
            for m in ARMS:
                samples[m] = {}
                for seed in SEEDS:
                    folder = root/f"{m}-{seed}"
                    (folder/"live").mkdir(parents=True)
                    write(folder/"plan.json", dict(calibration="fixture"))
                    scores = [dict(id=str(i),difficulty="easy" if i<45 else "medium" if i<100 else "hard",
                                   verdict="pass" if i==0 else "wrong") for i in range(182)]
                    write(folder/"live/scores.json", scores)
                    outcomes = {str(i):[int(m=="grpo")]+[0]*15 for i in range(24)}
                    samples[m][seed] = outcomes
                    tokens = 0 if m=="base" else 24576
                    live = {key:dict(solved=int(key in ("all","easy")),verdicts={})
                            for key in ("all","easy","medium","hard")}
                    write(folder/"done.json", dict(
                        training_tokens=tokens, outcomes=outcomes, live=live, session_wall_s=10,
                        accounting=dict(optimized=tokens,untrained=0), evaluation_tokens=100,live_tokens=100,
                        hashes={"plan.json":hashlib.sha256((folder/"plan.json").read_bytes()).hexdigest()}))
                    write(folder/"replayed.json", dict(sampled_verdicts={}, duplicates=0, truncated=0,
                          sha256=hashlib.sha256((folder/"done.json").read_bytes()).hexdigest()))
            write(root/"comparison.json",dict(budget=24576,seeds=SEEDS,calibration="fixture",
                  results=stats(samples),paired=paired(samples)))
            report = describe(root)
            self.assertEqual(report["paired"]["grpo-sft"]["1"]["mean"],1/16)
            self.assertEqual(report["transfer"]["base"]["all"]["solved"],[1]*3)
            plot(report,root/"test.png")
            self.assertTrue((root/"test.png").stat().st_size)
            write(root/"sft-42/plan.json", {})
            with self.assertRaises(ValueError):
                describe(root)
