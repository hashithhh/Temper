import unittest, re
from pathlib import Path


class Documentation(unittest.TestCase):
    def test_map(self):
        text = Path("docs/grpo_explained.md").read_text()
        self.assertEqual(len(re.findall(r"^\d+\. \*\*", text, re.M)), 10)
        for file, lines in {
            "src/temper.py": {
                20: "rewards.mean",
                21: "rewards.std",
                26: "exp()",
                27: "minimum",
                28: "clamp",
                31: "ref - current",
                32: "diff.exp()",
                33: "mask.sum",
            },
            "training/stages.py": {
                234: "cumsum",
                250: "advantages(",
                262: "disable_adapter",
                278: "cur.detach()",
                280: "/ n",
                288: "backward()",
            },
            "src/learn.py": {29: "log_softmax", 30: "gather"},
        }.items():
            code = Path(file).read_text().splitlines()
            for n, token in lines.items():
                self.assertIn(token, code[n - 1])
