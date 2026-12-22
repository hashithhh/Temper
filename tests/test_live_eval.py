import unittest
from live_eval import check, matches, aggregate, cases, json, Path, Counter


class Live(unittest.TestCase):
    def test_stdio(self):
        ts = [dict(input="4", output="8"), dict(input="3", output="6")]
        self.assertEqual(check("print(int(input())*2)", ts, None), "pass")
        self.assertEqual(check("print(8)", ts, None), "wrong")
        self.assertEqual(check("import os;os._exit(0)", ts, None), "exit")
        self.assertEqual(check('open("/etc/hostname")', ts, None), "runtime")
        self.assertEqual(check("import socket;socket.socket()", ts, None), "runtime")
        self.assertTrue(matches(" 1.0  2\n", "1 2"))
        self.assertFalse(matches("1 2", "1\n2"))

    def test_function(self):
        ts = [dict(input="[2,3]\n1", output="4")]
        src = "class Solution:\n def f(self, a: List[int], i: int):return a[i]+1"
        self.assertEqual(check(src, ts, "f"), "pass")
        self.assertEqual(check(src, ts, "other"), "runtime")

    def test_complete(self):
        manifest = json.loads(Path("logs/live-dates.json").read_text())
        rows = [
            dict(
                id=x["id"],
                difficulty=x["difficulty"],
                verdict="pass" if x["difficulty"] == "easy" else "wrong",
            )
            for x in manifest["selected"]
        ]
        report = aggregate(rows, manifest)
        self.assertEqual(report["easy"]["n"], 45)
        self.assertEqual(report["easy"]["pass_at_1"], 1)
        self.assertEqual(report["all"]["pass_at_1"], 45 / 182)
        with self.assertRaises(ValueError):
            aggregate(rows[:-1], manifest)

    def test_testcases(self):
        totals = Counter()
        with open("../data/v6/selected.jsonl") as f:
            for r in map(json.loads, f):
                tests = cases(r)
                totals[tests[0]["testtype"]] += len(tests)
        self.assertEqual(totals, dict(stdin=4472, functional=2807))
