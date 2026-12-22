import unittest
from tasks import EVAL, check, PAIRS
from analysis.audit import breakdown, GRID
from scripts.export_samples import formatted, build_request


class Audit(unittest.TestCase):
    def test_holdout(self):
        self.assertEqual(len(GRID), 994)
        self.assertTrue(set(GRID).isdisjoint(PAIRS))
        self.assertIsNone(check("bad syntax !", PAIRS, EVAL[0][1]))
        row = {
            "solutions": [
                "def f(a,b): return a*a+b*b",
                "def f(a,b): return 1",
                "def f(a,b): return min(a*a+b*b,314)",
                "def f(a,b): return 1//0",
            ]
        }
        self.assertEqual(breakdown([row]), (1, 1, 1, 1))

    def test_export(self):
        row = {
            "question_id": 2,
            "question_content": "add",
            "private_test_cases": "SECRET",
        }
        key, text = build_request(row, "livecodebench")
        self.assertNotIn("SECRET", text)
        self.assertEqual(
            formatted(key, ["code"], "livecodebench"),
            [{"question_id": "2", "code_list": ["code"]}],
        )
        self.assertEqual(len(formatted("x", ["a", "b"], "mbpp")), 2)
