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
    run(["dedup.py"])
    run(["-m", "unittest", "-v", "test_calibration"])
    shutil.copytree("logs", out / "audit", dirs_exist_ok=True)
    run(["calibrate.py", str(out / "calibration"), os.environ["TEMPER_NONCE"]])
elif sys.argv[1] == "train":
    from gate import require

    require(out / "calibration", os.environ["TEMPER_NONCE"])
    run(["-m", "unittest", "-v", "test_temper", "test_public", "test_workflow"])
    run(["learn.py", "--out", str(out / "learning"), "--every", "4"])
    run(["curves.py", str(out / "learning")])
else:
    raise ValueError("Unknown stage")
