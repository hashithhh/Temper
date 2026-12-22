"""Generate standalone Kaggle notebooks with the exact tested sources embedded."""

from pathlib import Path
import ast, nbformat as nb

tree = ast.parse(Path("scripts/build_notebook.py").read_text())


def literal(name):
    return next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and n.targets[0].id == name
    )


files = literal("paths") + [
    "training/__init__.py", "analysis/__init__.py", "logs/suite_ids.json",
    "analysis/passk.py", "analysis/sources.py", "evaluation/ingest.py",
    "training/stages.py", "src/reward_audit.py",
]
src = {p: Path(p).read_text() for p in files}
setup = literal("bootstrap")
header = setup[setup.index("root=") : setup.index("archive=")]
runner = setup[setup.index("def command") : setup.index("def stage")]
install = setup[
    setup.index("    for name,body") : setup.index(
        "    command(py,'-m','pip','install','-q','--no-deps'"
    )
]
stages = {
    "profile": (
        "06_Profile",
        "Captures one successful GRPO update. Constant-reward groups are logged and skipped. The first mixed group is a single cold measurement, including optimizer initialization. Synchronized wall times separate rollout, sandbox verification and update. CPU and CUDA operator activity is requested in step.json. A restricted GPU runtime may omit CUDA kernel events.",
    ),
    "scale": (
        "05_Scale",
        "Attach comparison.json from 03. Select between trained arms by held-out pass@1, then pass@16, then SFT. Repeat the winner for the first seed on 1.5B NF4 QLoRA. A longest-prompt generation and backward probe runs before optimization. Check aborted.json for insufficient memory. Results from one seed are exploratory.",
    ),
    "hack": (
        "04_Reward_Audit",
        "Attach comparison.json from 03; the audit refuses to start without the completed matched comparison. The weak arm reveals and rewards the first assertion. The hidden arm rewards the first two and reveals none. Both arms keep the same last assertion for independent audit, use 146 screened training tasks, the same budget, task order and per-step seeds. The arms differ in visibility and in the number of rewarded assertions, so differences cannot be attributed to visibility alone. gaps.json reports task-level gaps from complete groups with bootstrap intervals. suspects.json is a blinded review sheet; keep suspects-key.json closed until review.json labels every entry. The separate validation split measures transfer.",
    ),
    "compare": (
        "03_Compare",
        "Three seeds, 24576 generated training tokens per method and seed, counting EOS and excluding padding. Frozen base rollouts for rejection SFT. GRPO samples on policy. An incomplete last group is counted but receives no gradient. The base has no training budget. Evaluate 16 samples on each of 24 held-out MBPP train problems using all original tests. This is internal validation with a locked setup, separate from public benchmark scores.",
    ),
}
for mode, (name, desc) in stages.items():
    code = (
        "sources="
        + repr(src)
        + "\n"
        + f"mode={mode!r}\n"
        + """import sys,os,subprocess,tempfile,shutil,traceback,uuid
from pathlib import Path
inputs=Path('/kaggle/input')
base=Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()
def select(name,required=True):
    found=list(inputs.rglob(name)) if inputs.exists() else list(base.glob(name))
    if len(found)>1 or (required and not found):raise ValueError('Attach exactly one '+name)
    return found[0] if found else None
archive=select('Temper-results.zip')
out=base/('Temper-'+mode)
previous=select(out.name,False)
if previous and not out.exists():shutil.copytree(previous,out)
out.mkdir(exist_ok=True)
"""
        + header
        + runner
        + """try:
"""
        + install
        + """
    (out/'error.txt').unlink(missing_ok=True)
    command(py,'-m','evaluation.fetch')
    command(py,'-m','evaluation.live_dates',str(out/'live'))
    args=[py,'-u','-m','training.stages',mode,str(archive),str(out)]
    if mode=='scale':
        command(py,'-m','pip','install','-q','bitsandbytes==0.48.2')
    if mode in ('scale','hack'):
        args.append(str(select('comparison.json')))
    command(*args)
except Exception:
    (out/'error.txt').write_text(traceback.format_exc())
    print('BLOCKED. See run.log and error.txt.')
    traceback.print_exc()
finally:
    print(shutil.make_archive(str(out),'zip',base,out.name))
"""
    )
    ast.parse(code)
    book = nb.v4.new_notebook(
        metadata=dict(
            kernelspec=dict(name="python3", display_name="Python 3", language="python"),
            accelerator="GPU",
        )
    )
    book.cells = [
        nb.v4.new_markdown_cell(
            "# Temper • "
            + name
            + "\n\n"
            + desc
            + """

LiveCodeBench release_v6 uses contest_date ≥ 2025-01-01. The full 182 and easy-only 45 share the same greedy predictions. Comparison, audit and scaling save live/summary.json per model and seed. Profiling checks the selection only, keeping evaluation outside the measured step. The six pinned data files require about 4.5 GB.

Use a free Kaggle T4, Internet on. Attach the original **Temper-results.zip** from notebook 02 as a private input. If Kaggle unpacked it, attach the notebook output containing the ZIP. Scaling also needs the completed comparison output. Choose **Save Version → Save & Run All**. Only attach your own checkpoints. To resume on a new VM, attach the previous stage output directory alongside the calibration ZIP. Complete checkpoints are published every four groups and on completion. Evaluation resumes by problem. VM loss without persisted outputs cannot be recovered. Check error.txt and run.log before using any results. No GPU results are embedded."""
        ),
        nb.v4.new_code_cell(code),
    ]
    for i, c in enumerate(book.cells):
        c.id = f"{mode}-{i}"
    nb.validate(book)
    nb.write(book, "notebooks/" + name + ".ipynb")
    print(name, "schema, Python syntax and source assembly OK")
