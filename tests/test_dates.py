import unittest
from evaluation.live_dates import *


class Dates(unittest.TestCase):
    def test_boundary(self):
        self.assertFalse(included("2024-12-31T23:59:59"))
        self.assertTrue(included("2025-01-01T00:00:00"))
        with self.assertRaises(ValueError):
            included("unknown")

    def test_full(self):
        r = json.loads((DATA / "v6/manifest.json").read_text())
        self.assertEqual(r, json.loads(Path("logs/live-dates.json").read_text()))
        self.assertEqual(r["loaded"], 1055)
        self.assertEqual(r["difficulty"], dict(easy=45, medium=55, hard=82))
        self.assertEqual(len({x["id"] for x in r["selected"]}), 182)
        self.assertTrue(all(included(x["contest_date"]) for x in r["selected"]))
        self.assertEqual(
            [v["retained"] for v in r["shards"].values()], [0, 0, 0, 0, 7, 175]
        )
