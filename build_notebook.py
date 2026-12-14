from pathlib import Path
import json, ast, nbformat as nb, hashlib

paths = [
    "temper.py",
    "tasks.py",
    "learn.py",
    "curves.py",
    "fetch.py",
    "prepare.py",
    "public_run.py",
    "score.py",
    "wasm_runner.py",
    "reward.py",
    "test_temper.py",
    "test_public.py",
    "gpu_run.py",
    "LICENSE",
    "logs/oracles.jsonl",
    "logs/split.json",
]
sources = {p: Path(p).read_text() for p in paths}
book = nb.v4.new_notebook(
    metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python")
    )
)
m = nb.v4.new_markdown_cell
c = nb.v4.new_code_cell
book.cells = [
    m("""# Temper • first GPU run
Use a fresh **free T4** session on Kaggle or Colab with Internet enabled, or Linux/WSL on an RTX 4050. Select GPU before Run all. This notebook does not request credentials, publish data or purchase compute. Source, split metadata and reference checks are embedded. Pinned model weights and public datasets are fetched on first use.

This stage checks the hidden-reward signal with FP16 LoRA. It stops for review before any follow-on experiments. Download **Temper-GPU-results.zip** even if the run fails. The ZIP contains one gpu_results folder. CPU measurements are not GPU results."""),
    c("""import sys, subprocess, pathlib, tempfile, os, shutil
from IPython.display import display, FileLink
root=pathlib.Path(tempfile.mkdtemp(prefix='temper_',dir='.')).resolve()
work=root/'project'
work.mkdir()
archive=root/'Temper-GPU-results.zip'
print('Experiment directory',root)
subprocess.check_call([sys.executable,'-c','import torch; assert torch.cuda.is_available(), "Enable GPU in the runtime"; print(torch.cuda.get_device_name(0))'])"""),
    m("## Embedded source and split evidence"),
    c(
        "sources="
        + repr(sources)
        + """
for name,body in sources.items():
    path=work/name
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(body,encoding='utf-8')"""
    ),
    m(
        "## Run the isolated training process\nUse the runtime’s CUDA-enabled PyTorch. Packages are installed in a temporary virtual environment. The CPU-operator profiler and synchronized GPU wall timings are separate."
    ),
    c("""env_dir=root/'venv'
try:
    subprocess.check_call([sys.executable,'-m','venv','--system-site-packages',str(env_dir)])
    py=str(env_dir/'bin'/'python')
    subprocess.check_call([py,'-m','pip','install','-q','transformers==4.57.3','peft==0.18.0','accelerate==1.12.0','trl==0.24.0','wasmtime==51.0.0','pyarrow','matplotlib'])
    env=dict(os.environ,HF_HUB_DISABLE_XET='1',TOKENIZERS_PARALLELISM='false',USE_TF='0')
    subprocess.check_call([py,'gpu_run.py'],cwd=work,env=env)
finally:
    if archive.exists():
        print(archive)
        display(FileLink(str(archive.relative_to(pathlib.Path.cwd()))))"""),
    c("""from IPython.display import Image
plot=work/'gpu_results'/'learning'/'learning.png'
if plot.exists():display(Image(filename=str(plot)))
if 'google.colab' in sys.modules:
    from google.colab import files
    files.download(str(archive))
else:
    print('Download this file from the notebook file browser:',archive)"""),
]
for cell in book.cells:
    if cell.cell_type == "code":
        ast.parse(cell.source)
nb.validate(book)
nb.write(book, "notebooks/01_Temper_GPU.ipynb")
