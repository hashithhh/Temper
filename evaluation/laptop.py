"""Native Windows or Linux GPU generation. Generated Python is ONLY stored as text."""

import json, sys, os, time, zipfile, traceback, hashlib
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
dest = ROOT / "answers"


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lcb_generate import generate
    from generate_cal import REV, MODEL, main as calibration

    payload = Path("questions.json").read_bytes()
    if (
        hashlib.sha256(payload).hexdigest()
        != Path("questions.sha256").read_text().strip()
    ):
        raise ValueError("Damaged questions")
    inputs = json.loads(payload)
    assert len(inputs["live"]) == 182 and len(inputs["calibration"]) == 542
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Check NVIDIA driver and CUDA PyTorch installation."
        )
    free, total = torch.cuda.mem_get_info()
    print(torch.cuda.get_device_name(), free, "free bytes of", total, flush=True)
    if free < 2700 * 1024**2:
        raise RuntimeError("Close GPU apps and retry. Less than 2700 MiB free.")
    (dest / "system.json").write_text(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                free=free,
                total=total,
                torch=torch.__version__,
                revision=REV,
                precision="fp16",
            )
        )
    )
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, padding_side="left")
    model = (
        AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=torch.float16)
        .to("cuda")
        .eval()
    )
    print("LiveCodeBench generation. No generated code runs locally.", flush=True)
    generate(model, tok, inputs["live"], dest / "live", REV + "-fp16", batch=2)
    print("EvalPlus calibration generation", flush=True)
    os.environ["TEMPER_TEMPLATE"] = "prefill"
    calibration(inputs["calibration"], model, tok, dest / "calibration" / "prefill")
    print("Generation finished. Return Temper-GPU-answers.zip for isolated scoring.")


class Tee:
    def __init__(self, log):
        self.log = log

    def write(self, s):
        sys.__stdout__.write(s)
        self.log.write(s)
        self.flush()

    def flush(self):
        sys.__stdout__.flush()
        self.log.flush()


if __name__ == "__main__":
    dest.mkdir(exist_ok=True)
    try:
        with (
            (dest / "run.log").open("a", encoding="utf8") as log,
            redirect_stdout(Tee(log)),
            redirect_stderr(Tee(log)),
        ):
            try:
                main()
            except BaseException:
                traceback.print_exc()
                raise
    finally:
        with zipfile.ZipFile("Temper-GPU-answers.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f in dest.rglob("*"):
                if f.is_file() and f.suffix in (".json", ".log"):
                    z.write(f, f.relative_to(ROOT))
