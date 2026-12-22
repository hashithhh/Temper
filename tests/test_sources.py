import json
from pathlib import Path
import unittest
import zipfile

from analysis.sources import verify_sources


class Sources(unittest.TestCase):
    def test_archived_plans(self):
        with zipfile.ZipFile("study/matched/comparison.zip") as archive:
            for arm in ("base", "sft", "grpo"):
                for seed in (17, 42, 91):
                    plan = json.loads(archive.read(f"{arm}-{seed}/plan.json"))
                    verify_sources(plan["sources"])

    def test_rejects_unexpected_paths(self):
        with self.assertRaises(ValueError):
            verify_sources({"../stages.py": "unexpected"})

    def test_notebook_sources(self):
        # Check the shipped notebooks before a rebuild could mask stale code.
        import ast

        books = sorted(Path("notebooks").glob("0[2-6]_*.ipynb"))
        self.assertEqual(len(books), 5)
        for path in books:
            book = json.loads(path.read_text())
            code = ["".join(cell["source"]) for cell in book["cells"] if cell["cell_type"] == "code"]
            trees = [ast.parse(body) for body in code]
            embedded = ast.literal_eval(trees[0].body[0].value)
            self.assertIn("src/temper.py", embedded)
            if not path.name.startswith("02_"):
                self.assertIn("training/stages.py", embedded)
            for name, body in embedded.items():
                self.assertEqual(Path(name).read_text(), body, (path, name))
