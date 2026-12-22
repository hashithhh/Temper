from pathlib import Path
import json, ast, nbformat as nb, hashlib

paths = [
    "tests/__init__.py",
    "evaluation/__init__.py",
    "scripts/__init__.py",
    "src/temper.py",
    "src/tasks.py",
    "src/learn.py",
    "partition.py",
    "curves.py",
    "evaluation/fetch.py",
    "logs/lcb-shards.json",
    "logs/live-dates.json",
    "evaluation/live_dates.py",
    "src/live_eval.py",
    "src/live_report.py",
    "src/sandbox_lock.py",
    "tests/test_live_eval.py",
    "src/lcb_generate.py",
    "tests/test_dates.py",
    "prepare.py",
    "public_run.py",
    "src/score.py",
    "src/wasm_runner.py",
    "src/reward.py",
    "tests/test_temper.py",
    "tests/test_public.py",
    "scripts/gpu_run.py",
    "tests/test_workflow.py",
    "tests/test_calibration.py",
    "src/recovery.py",
    "evaluation/judge.py",
    "evaluation/generate_cal.py",
    "evaluation/calibrate.py",
    "src/gate.py",
    "dedup.py",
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
intro = """# Temper • calibration before training
Use a fresh **free Kaggle T4**, Internet on, **Save Version → Save & Run All**. No user input during execution. Linux with CUDA and libseccomp is required. The first code cell downloads verified data and evaluates the original Qwen2.5-Coder-0.5B-Instruct checkpoint without adapters. It never starts GRPO.

[Qwen report, page 21](https://arxiv.org/pdf/2409.12186#page=21) gives 57.3% HumanEval+ and 43.7% MBPP+. The gate requires ≥86/164 and ≥147/378 respectively. One greedy answer per problem. If either misses, inspect the diagnostic counters. A second full run switches from a prefilled answer to direct chat and fenced or plain code extraction. Attempts are scored separately. No task selection. The original 24-problem result is a **pilot sanity check, not evidence**.

LiveCodeBench release_v6 uses every contest from 2025-01-01 inclusive. All 182 tasks and the 45 easy tasks are scored separately from one greedy answer per task. Results appear under live/base. These scores never replace the HumanEval+ or MBPP+ gates. The six pinned source files require about 4.5 GB of downloads.

For recovery after a kernel restart, rerun all cells in the same output directory. For a replacement VM, attach your own saved output as a private input and set RESUME to the path of its Temper-results directory before starting. A lost VM without saved files cannot be recovered. Do not attach third-party checkpoints. Download **Temper-results.zip** from Output even on a blocked run."""
bootstrap = """import sys,os,subprocess,tempfile,shutil,uuid,traceback
from pathlib import Path
RESUME = None
ready=False
base=Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()
out=(base/'Temper-results').resolve()
if RESUME and not out.exists():
    shutil.copytree(RESUME,out)
out.mkdir(exist_ok=True)
root=Path(tempfile.mkdtemp(prefix='temper-'))
work=root/'project'
work.mkdir()
env=dict(os.environ,PYTHONPATH=str(work/"src"),HF_HUB_DISABLE_XET='1',TOKENIZERS_PARALLELISM='false',USE_TF='0',USE_FLAX='0',TEMPER_NONCE=uuid.uuid4().hex,PYTHONHASHSEED='0')
archive=base/'Temper-results.zip'
def bundle():
    temp=shutil.make_archive(str(base/'partial-temper'),'zip',base,out.name)
    Path(temp).replace(archive)
    print('Saved',archive)
def command(*args):
    with (out/'run.log').open('a') as log:
        with subprocess.Popen(args,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as proc:
            for line in proc.stdout:
                print(line,end='',flush=True)
                print(line,end='',file=log,flush=True)
        if proc.returncode:raise RuntimeError('See Temper-results/run.log')
def stage(name):
    command(py,'-u','-m','scripts.gpu_run',name,str(out))
try:
    for name,body in sources.items():
        path=work/name
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(body,encoding='utf-8')
    command(sys.executable,'-m','venv','--system-site-packages',str(root/'venv'))
    py=str(root/'venv/bin/python')
    command(py,'-m','pip','install','-q','transformers==4.57.3','peft==0.18.0','accelerate==1.12.0','trl==0.24.0','wasmtime==51.0.0','pyarrow','matplotlib','tree-sitter==0.25.2','tree-sitter-python==0.25.0','tempdir','wget','appdirs','termcolor','psutil')
    command(py,'-m','pip','install','-q','--no-deps','git+https://github.com/evalplus/evalplus.git@26d6d00bb1fd0fa37f39c99d5290da67891d1c5e')
    (out/'calibration-error.txt').unlink(missing_ok=True)
    stage('calibrate')
    ready=True
except Exception:
    (out/'calibration-error.txt').write_text(traceback.format_exc())
    print('BLOCKED. Download Temper-results.zip for diagnosis.')
    traceback.print_exc()
finally:
    bundle()
"""
audit = json.loads(Path("logs/dedup.json").read_text())
audittext = """## MBPP exclusion audit
Of 374 rows, 207 remain. Each of the 167 drops has one primary reason, in priority order. ID overlap accounts for 108, exact normalized text for 1, shared function name for 25, similarity alone for 24 and ambiguous function interfaces for 9. Flags overlap. See audit/dedup.json for every matching ID, both texts and secondary flags.

Similarity is Jaccard intersection over union of lowercase alphanumeric word trigram sets after removing examples starting at assert or >>>. The cutoff is inclusive at 0.50. Five closest similarity-only exclusions follow.

|Train|Matched task|Jaccard|Training text|Evaluation text|
|---|---|---|---|---|
"""
for row in audit["borderline"]:
    audittext += (
        "|"
        + "|".join(
            str(x).replace("|", "&#124;").replace("\n", " ")
            for x in [
                row["train"],
                ", ".join(row["hits"]["similarity"]),
                row["jaccard"],
                row["train_text"],
                row["eval_text"],
            ]
        )
        + "|\n"
    )
Path("docs/dedup.md").write_text(audittext)
book.cells = [
    m(intro),
    c("sources=" + repr(sources) + "\n" + bootstrap),
    m(audittext),
    m("""## Gated FP16 LoRA
The second code cell independently verifies full score counts. Every four prompt groups, at early stop and at the end, the learning folder receives a complete snapshot with adapter, AdamW moments, gradient scaler, RNGs, raw metrics, summary and plots. Only completed checkpoints are used. A flat reward curve halts the study. The output ZIP is refreshed after each stage."""),
    c("""try:
    if ready:
        (out/'training-error.txt').unlink(missing_ok=True)
        stage('train')
    else:print('GRPO skipped. Calibration required.')
except Exception:
    (out/'training-error.txt').write_text(traceback.format_exc())
    print('BLOCKED. Download Temper-results.zip for diagnosis.')
    traceback.print_exc()
finally:
    bundle()"""),
]
book.metadata["accelerator"] = "GPU"
book.metadata["kaggle"] = {
    "isInternetEnabled": True,
    "accelerator": "nvidiaTeslaT4",
    "language": "python",
    "sourceType": "notebook",
    "isGpuEnabled": True,
}
for i, cell in enumerate(book.cells):
    cell.id = f"temper-{i}"
nb.validate(book)
nb.write(book, "notebooks/02_Temper_Calibrate.ipynb")
