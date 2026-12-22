"""Offline regression checks with isolated, deliberately damaged inputs."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from demo import ROOT
from verify_v2 import verify


class Verification(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("docs/v2-results.md", "docs/v2-pool.json", "study/v2/counts.csv",
                     "study/v2/training.json", "study/v2/comparison.json"):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)

    def test_one_changed_count_fails_cli(self):
        path = self.root / "study/v2/counts.csv"
        with path.open(newline="") as stream:
            rows = list(csv.reader(stream))
        column = rows[0].index("passes")
        rows[1][column] = str((int(rows[1][column]) + 1) % 9)
        with path.open("w", newline="") as stream:
            csv.writer(stream).writerows(rows)
        run = subprocess.run([sys.executable, "verify_v2.py", "--root", self.root],
                             text=True, capture_output=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("comparison.json base pass@1 mean", run.stderr)

    def test_changed_table(self):
        path = self.root / "docs/v2-results.md"
        path.write_text(path.read_text().replace("1,014/4,800", "1,013/4,800"))
        with self.assertRaisesRegex(ValueError, "v2-results.md data row"):
            verify(self.root)

    def test_changed_task_split(self):
        path = self.root / "study/v2/comparison.json"
        report = json.loads(path.read_text())
        report["paired"]["grpo-sft"]["1"]["improved"].pop()
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "grpo-sft pass@1 improved"):
            verify(self.root)

    def test_isolated_demo(self):
        output = subprocess.check_output([sys.executable, "-I", "-S", "demo.py"], text=True)
        self.assertTrue(output.startswith("Temper v2"))
        self.assertLess(output.index("65/42/93"), output.index("History | v1"))
        for value in ("+1.69 pp", "Recomputed (Python)", "Recorded (NumPy)", "34.54%"):
            self.assertIn(value, output)
