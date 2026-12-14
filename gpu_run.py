"""One-stage GPU launch with failure logs and a single output archive."""

import pathlib, subprocess, sys, shutil, os, traceback, json

base = pathlib.Path.cwd()
out = base / "gpu_results"
out.mkdir(exist_ok=False)


def run(args):
    with (out / "run.log").open("a") as f:
        cmd = [sys.executable, "-u"] + args
        print(cmd, file=f)
        with subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as child:
            for line in child.stdout:
                print(line, end="", flush=True)
                print(line, end="", file=f, flush=True)
        if child.returncode:
            raise RuntimeError(str(args) + " failed")


try:
    run(
        [
            "-c",
            'import torch; assert torch.cuda.is_available(), "Select GPU"; print(torch.__version__,torch.cuda.get_device_properties(0))',
        ]
    )
    run(["fetch.py"])
    run(["-m", "unittest", "-v", "test_temper", "test_public"])
    run(["learn.py", "--out", str(out / "learning")])
    run(["curves.py", str(out / "learning")])
except BaseException:
    (out / "error.txt").write_text(traceback.format_exc())
    raise
finally:
    shutil.copytree(
        "logs", out / "audit", ignore=shutil.ignore_patterns("smoke", "preflight")
    )
    shutil.make_archive(
        str(base.parent / "Temper-GPU-results"), "zip", base, "gpu_results"
    )
