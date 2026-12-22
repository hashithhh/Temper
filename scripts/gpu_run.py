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
    run(["-m", "evaluation.fetch"])
    run(["-m", "evaluation.live_dates", str(out / "live")])
    run(["-m", "unittest", "-v", "tests.test_dates", "tests.test_live_eval"])
    run(["dedup.py"])
    run(["-m", "unittest", "-v", "tests.test_calibration"])
    shutil.copytree("logs", out / "audit", dirs_exist_ok=True)
    try:
        run(["-m", "evaluation.calibrate", str(out / "calibration"), os.environ["TEMPER_NONCE"]])
    finally:
        # Independent benchmark. Never open the training gate from LiveCodeBench.
        if (out / "calibration/prefill/diagnostics.json").exists():
            run(["src/lcb_generate.py", "cuda", str(out / "live/base")])
            run(["src/live_eval.py", str(out / "live/base")])
elif sys.argv[1] == "train":
    from gate import require

    require(out / "calibration", os.environ["TEMPER_NONCE"])
    run(["-m", "unittest", "-v", "tests.test_temper", "tests.test_public", "tests.test_workflow"])
    run(["-m", "learn", "--out", str(out / "learning"), "--every", "4"])
    run(["curves.py", str(out / "learning")])
else:
    raise ValueError("Unknown stage")
