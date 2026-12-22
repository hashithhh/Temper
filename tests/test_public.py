import unittest
from prepare import eligible
from reward import check_train, messages
from wasm_runner import execute
from public_run import tasks


class Public(unittest.TestCase):
    def test_capabilities(self):
        self.assertEqual(execute("import os;print(len(os.environ))").strip(), "0")
        with self.assertRaises(ValueError):
            execute("open('/etc/hostname').read()")
        with self.assertRaises(ValueError):
            execute("import socket;socket.socket()")
        with self.assertRaises(ValueError):
            execute("while True: pass")

    def test_splits(self):
        rows, log = eligible()
        self.assertEqual(len(rows), len(set(log["ids"])))
        self.assertEqual(len(list(tasks())), 24)
        row = rows[0]
        self.assertTrue(all(t not in str(messages(row)) for t in row["test_list"]))
        self.assertEqual(check_train(row, row["code"])[0], 1)
        self.assertEqual(check_train(row, "pass")[0], 0)
