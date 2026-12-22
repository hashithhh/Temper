from pathlib import Path
import json, gzip, hashlib, zipfile, ast

inputs = {
    "live": [
        {k: r[k] for k in ("question_id", "question_content", "starter_code")}
        for r in map(json.loads, open("../data/v6/selected.jsonl"))
    ],
    "calibration": [
        {k: r[k] for k in ("task_id", "prompt")}
        for name in "hm"
        for r in map(json.loads, gzip.open("../data/" + name + ".gz"))
    ],
}
assert len(inputs["live"]) == 182 and len(inputs["calibration"]) == 542
payload = json.dumps(inputs).encode()
s = Path("evaluation/generate_cal.py").read_text()
s = (
    s[: s.index("def main()")]
    + """def main(problems,m,t,dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    for r in problems:
        key=r['task_id'].replace('/','-')
        if not (dest/(key+'.json')).exists():rows.append((key,prompt(t,r['prompt'])))
    b=2
    rows.sort(key=lambda p:len(p[1]))
"""
    + s[s.index("    start = time.monotonic()") : s.index("if __name__")]
)
ast.parse(s)
cmd = r"""@echo off
cd /d "%~dp0"
echo Temper - FP16 generation only. Downloads CUDA PyTorch and model weights.
if not exist "env\Scripts\python.exe" (
 python -m venv env
 if errorlevel 1 goto fail
)
env\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 goto fail
env\Scripts\python.exe -m pip install transformers==4.57.3
if errorlevel 1 goto fail
env\Scripts\python.exe -u laptop.py
if errorlevel 1 goto fail
echo Upload Temper-GPU-answers.zip.
pause
exit /b 0
:fail
echo Stopped. Check the error above. Re-run this file to resume.
pause
exit /b 1
"""
with zipfile.ZipFile("../Temper-Laptop.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in ["gate.py", "laptop.py", "lcb_generate.py"]:
        z.write(Path("evaluation" if p == "laptop.py" else "src") / p, p)
    z.writestr("generate_cal.py", s)
    z.writestr("questions.json", payload)
    z.writestr("questions.sha256", hashlib.sha256(payload).hexdigest())
    z.writestr("START-WINDOWS.cmd", cmd.replace("\n", "\r\n"))
    z.writestr(
        "README.txt",
        """Use Python 3.11 or 3.12 on PATH, NVIDIA drivers and a CUDA-capable GPU. Plug in and keep the laptop awake. Extract fully to a short writable path. Windows: double-click START-WINDOWS.cmd. Linux with CUDA PyTorch and transformers 4.57.3 installed: python laptop.py. The Windows script creates env and installs pinned packages. The first run downloads model weights. Run again to resume. This generates answers only. No generated code is executed. Upload Temper-GPU-answers.zip. The prompt-only bundle uses EvalPlus HumanEval+ v0.1.10, MBPP+ v0.2.0 and livecodebench/code_generation_lite release_v6. No private tests are included.""",
    )
