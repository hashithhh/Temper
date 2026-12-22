"""Separate interpreter so EvalPlus forks before any PyTorch thread pools."""

import unittest, json, tempfile
from pathlib import Path
from evaluation.calibrate import extract
from evaluation.judge import run, suite
from gate import ids, require, REV


class Sandbox(unittest.TestCase):
    def test_execution(self):
        self.assertEqual(run(), 0)
        task = next(suite())
        src = task["prompt"] + task["canonical_solution"]
        self.assertEqual(run(task, src), 0)
        for forbidden in [
            'open("/etc/hostname")',
            "import socket; socket.socket()",
            "import os; os._exit(0)",
        ]:
            self.assertNotEqual(run(task, forbidden + "\n" + src), 0)
        self.assertNotEqual(
            run(task, "def has_close_elements(numbers, threshold):return False"), 0
        )

    def test_extraction(self):
        code = "def solve(x):return x"
        for template, raw in [
            ("prefill", code + "\n```"),
            ("chat", "Done\n```python\n" + code + "\n```"),
            ("chat", code),
        ]:
            self.assertEqual(extract(raw, "solve", template)[0], code)
        self.assertFalse(extract(code, "other", "chat")[0])

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "prefill").mkdir()
            (root / "gate.json").write_text(
                json.dumps(
                    dict(template="prefill", nonce="new", revision=REV, passed=True)
                )
            )
            with self.assertRaises(RuntimeError):
                require(root, "old")
            p = root / "prefill/scores.json"
            p.write_text(json.dumps([dict(id=k, status=1) for k in ids()]))
            with self.assertRaises(RuntimeError):
                require(root, "new")
            p.write_text("[]")
            with self.assertRaises(ValueError):
                require(root, "new")
