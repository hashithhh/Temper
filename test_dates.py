import unittest
from live_dates import *


class Dates(unittest.TestCase):
    def test_dates(self):
        bound = date(2025, 1, 12)
        self.assertFalse(after("2025-01-12T23:59:59", bound))
        self.assertTrue(after("2025-01-13", bound))
        with self.assertRaises(ValueError):
            after("unknown", bound)
        self.assertEqual(
            {k for k, q, r in selected_tasks()},
            {"abc389_a", "abc389_b", "abc390_a", "abc390_b"},
        )
