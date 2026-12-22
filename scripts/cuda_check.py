"""Run python -m scripts.cuda_check --synthetic-only before the full pinned check.

This probe never modifies a pretrained model and never opens a training gate.
"""
import argparse
import hashlib
import json
import platform
import random
import shutil
import subprocess
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

from gate import REV, tokenizer_source


def runtime():
    print(platform.python_version(), torch.__version__, torch.version.cuda)
    for package in ("transformers", "peft", "accelerate", "trl", "bitsandbytes"):
        try:
            print(package, version(package))
        except PackageNotFoundError:
            print(package, "unavailable")
    print(subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,driver_version,memory.free,memory.total",
        "--format=csv",
    ], text=True).strip())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    print(torch.cuda.get_device_name(), "free/total", torch.cuda.mem_get_info())
    print("disk bytes free", shutil.disk_usage(".").free)


def synthetic():
    # One frozen linear projection with a rank-4 trainable residual.
    torch.manual_seed(42)
    random.seed(42)
    base = torch.randn(32, 32, device="cuda", dtype=torch.float16)
    x = torch.randn(8, 32, device="cuda", dtype=torch.float16)
    a = torch.nn.Parameter(torch.randn(32, 4, device="cuda"))
    b = torch.nn.Parameter(torch.zeros(4, 32, device="cuda"))
    params = [a, b]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", init_scale=256)
    with torch.autocast("cuda", dtype=torch.float16):
        out = x @ base + x @ a @ b
    assert out.dtype == torch.float16 and not base.requires_grad
    scaler.scale(out.float().square().mean()).backward()
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
    assert norm > 0
    scaler.step(opt)
    scaler.update()
    assert b.count_nonzero() and all(p.dtype == torch.float32 for p in params)
    assert all(
        opt.state[p][k].dtype == torch.float32
        for p in params for k in ("exp_avg", "exp_avg_sq")
    )
    prompts = list(range(32))
    random.shuffle(prompts)
    def next_inputs():
        return random.choice(prompts), torch.rand(8), torch.rand(8, device="cuda")

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "probe.pt"
        torch.save(dict(weights=[p.detach() for p in params], opt=opt.state_dict(),
                        scaler=scaler.state_dict(), cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state(), python=random.getstate()), path)
        expected = next_inputs()
        state = torch.load(path, weights_only=True, map_location="cpu")
        restored = [torch.nn.Parameter(p.cuda()) for p in state["weights"]]
        resumed = torch.optim.AdamW(restored)
        resumed.load_state_dict(state["opt"])
        second = torch.amp.GradScaler("cuda", init_scale=8)
        second.load_state_dict(state["scaler"])
        random.setstate(state["python"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        actual = next_inputs()
        assert actual[0] == expected[0]
        assert all(torch.equal(x, y) for x, y in zip(actual[1:], expected[1:]))
        assert second.state_dict() == scaler.state_dict()
        for p, q in zip(params, restored, strict=True):
            assert torch.equal(p, q)
            for key in ("step", "exp_avg", "exp_avg_sq"):
                assert torch.equal(opt.state[p][key], resumed.state[q][key])
        print("synthetic seed 42, FP16 autocast, FP32 weights and moments",
              "gradient norm", norm.item(), "scale", second.get_scale(),
              "checkpoint bytes", path.stat().st_size, "next synthetic ID", actual[0])
        print("weights, optimizer, scaler, Python/CPU/CUDA RNG replay passed")


@torch.inference_mode()
def pinned(runtime_version):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from evaluation.generate_cal import MODEL, REV as generator_revision

    assert REV == generator_revision and torch.__version__ == runtime_version
    tok = AutoTokenizer.from_pretrained(tokenizer_source(MODEL, REV), revision=REV)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, dtype=torch.float16
    ).cuda().eval()
    assert model.config._commit_hash == REV and model.dtype == torch.float16
    x = tok("def double(x):\n    return", return_tensors="pt").to("cuda")
    def sample():
        return model.generate(**x, do_sample=False, max_new_tokens=16,
                              pad_token_id=tok.pad_token_id)
    first = sample()
    assert torch.equal(first, sample())
    digest = hashlib.sha256(json.dumps(first.tolist()).encode()).hexdigest()
    print("greedy replay passed", MODEL, REV, digest,
          "peak allocated", torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--torch-build", default="2.8.0+cu128",
                        choices=["2.8.0+cu128", "2.14.0+cu130"])
    args = parser.parse_args()
    runtime()
    synthetic()
    if not args.synthetic_only:
        pinned(args.torch_build)
