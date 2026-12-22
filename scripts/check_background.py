"""Simulate a failed calibration subprocess. No model is run."""
from pathlib import Path
import nbformat, os, tempfile, zipfile, contextlib, io
from unittest.mock import patch
book=nbformat.read('notebooks/02_Temper_Calibrate.ipynb',as_version=4)
calls=[]
class Stub:
    def __init__(self,args,**kwargs):
        calls.append(args)
        self.stdout=['mock process log\n']
        self.returncode=int('calibrate' in args)
    def __enter__(self):return self
    def __exit__(self,*args):pass
with tempfile.TemporaryDirectory() as tmp,contextlib.chdir(tmp),patch('subprocess.Popen',Stub):
    scope={}
    with contextlib.redirect_stderr(io.StringIO()):
        for cell in book.cells:
            if cell.cell_type=='code':exec(cell.source,scope)
    assert not scope['ready']
    assert any('calibrate' in c for c in calls) and not any('train' in c for c in calls)
    with zipfile.ZipFile('Temper-results.zip') as z:
        assert z.testzip() is None
        assert 'Temper-results/calibration-error.txt' in z.namelist()
        assert 'Temper-results/run.log' in z.namelist()
    print('Simulated calibration subprocess failure preserved logs and blocked training.')
