import unittest
from analysis.verify_successes import passed


class Successes(unittest.TestCase):
    def test_guest(self):
        task = dict(test_setup_code="")
        test = "assert increment(10) == 11"
        self.assertTrue(passed(task, "def increment(x): return x + 1", test))
        self.assertFalse(passed(task, "def increment(x): return x", test))
        self.assertFalse(passed(task, "def increment(x): raise ValueError()", test))
