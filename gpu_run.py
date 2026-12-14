"""Noninteractive stages. The trainer independently verifies the calibration."""

import pathlib, subprocess, sys, shutil, os, traceback, json

out = pathlib.Path(sys.argv[2])


def run(args):
    subprocess.run([sys.executable, "-u", *args], check=True)


if sys.argv[1] == "calibrate":
    run(
        [
            "-c",
            'import torch; assert torch.cuda.is_available(), "Select GPU"; print(torch.__version__,torch.cuda.get_device_properties(0))',
        ]
    )
    run(["fetch.py"])
    run(["live_dates.py", str(out / "live")])
    run(["-m", "unittest", "-v", "test_dates", "test_live_eval"])
    run(["dedup.py"])
    run(["-m", "unittest", "-v", "test_calibration"])
    shutil.copytree("logs", out / "audit", dirs_exist_ok=True)
    try:
        run(["calibrate.py", str(out / "calibration"), os.environ["TEMPER_NONCE"]])
    finally:
        # Independent benchmark. Never open the training gate from LiveCodeBench.
        if (out / "calibration/prefill/diagnostics.json").exists():
            run(["lcb_generate.py", "cuda", str(out / "live/base")])
            run(["live_eval.py", str(out / "live/base")])
elif sys.argv[1] == "train":
    from gate import require

    require(out / "calibration", os.environ["TEMPER_NONCE"])
    run(["-m", "unittest", "-v", "test_temper", "test_public", "test_workflow"])
    run(["learn.py", "--out", str(out / "learning"), "--every", "4"])
    run(["curves.py", str(out / "learning")])
else:
    raise ValueError("Unknown stage")
