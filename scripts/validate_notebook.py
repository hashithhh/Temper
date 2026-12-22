"""Validate the embedded notebook source against the files in this commit."""

import ast
import os
import subprocess
import sys
import tempfile

import nbformat
from pathlib import Path

book = nbformat.read("notebooks/02_Temper_Calibrate.ipynb", as_version=4)
nbformat.validate(book)
for cell in book.cells:
    if cell.cell_type == "code":
        tree = ast.parse(cell.source)
        if cell.source.startswith("sources="):
            sources = ast.literal_eval(tree.body[0].value)
with tempfile.TemporaryDirectory() as workspace:
    # The embedded code expects ../data relative to the project. Verify the
    # cached inputs offline without creating anything in the dataset directory.
    tmp = Path(workspace) / "project"
    tmp.mkdir()
    (tmp.parent / "data").symlink_to(Path("../data").resolve(strict=True), target_is_directory=True)
    for k, v in sources.items():
        assert v == Path(k).read_text()
        dest = Path(tmp) / k
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_text(v)
    print("Notebook schema, code cells and embedded sources validated", flush=True)
    for args in [
        ["-m", "evaluation.fetch", "--check"],
        ["-m", "unittest", "-v", "tests.test_calibration"],
        ["-m", "unittest", "-v", "tests.test_temper", "tests.test_public", "tests.test_workflow"],
    ]:
        subprocess.run([sys.executable, *args], cwd=tmp, env=dict(os.environ, PYTHONPATH="src"), check=True)
