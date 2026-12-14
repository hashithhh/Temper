"""Validate the embedded notebook source against the files in this commit."""

import ast, nbformat, tempfile, subprocess, sys
from pathlib import Path

book = nbformat.read("notebooks/02_Temper_Calibrate.ipynb", as_version=4)
nbformat.validate(book)
for cell in book.cells:
    if cell.cell_type == "code":
        tree = ast.parse(cell.source)
        if cell.source.startswith("sources="):
            sources = ast.literal_eval(tree.body[0].value)
with tempfile.TemporaryDirectory(dir="..") as tmp:
    for k, v in sources.items():
        assert v == Path(k).read_text()
        dest = Path(tmp) / k
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_text(v)
    print("Notebook schema, code cells and embedded sources validated", flush=True)
    for args in [
        ["fetch.py"],
        ["-m", "unittest", "-v", "test_calibration"],
        ["-m", "unittest", "-v", "test_temper", "test_public", "test_workflow"],
    ]:
        subprocess.run([sys.executable, *args], cwd=tmp, check=True)
