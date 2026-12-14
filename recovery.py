"""Publish complete checkpoints by rename within one filesystem."""

import json, os, random, subprocess, sys, tempfile, shutil
from pathlib import Path
import torch
from safetensors.torch import load_file
from peft import set_peft_model_state_dict, get_peft_model_state_dict


def fp32(model, opt):
    tensors = [p for p in model.parameters() if p.requires_grad]
    tensors += [
        t
        for state in opt.state.values()
        for t in state.values()
        if torch.is_tensor(t) and t.is_floating_point()
    ]
    if not tensors or any(t.dtype != torch.float32 for t in tensors):
        raise TypeError("Expected FP32 LoRA and AdamW")


def save(out, model, opt, scaler, rows, summary, config, cuda):
    fp32(model, opt)
    n = len(rows)
    stage = Path(tempfile.mkdtemp(dir=out, prefix=".pending-"))
    model.save_pretrained(stage, save_embedding_layers=False)
    torch.save(
        dict(
            config=config,
            step=n,
            optimizer=opt.state_dict(),
            scaler=scaler.state_dict(),
            python=random.getstate(),
            rng=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state() if cuda else None,
        ),
        stage / "state.pt",
    )
    (stage / "metrics.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    )
    (stage / "summary.json").write_text(json.dumps(summary, allow_nan=False))
    subprocess.run([sys.executable, "curves.py", str(stage)], check=True)
    dest = out / f"checkpoint-{n}"
    stage.rename(dest)
    shutil.copyfile(dest / "learning.png", out / "learning.png")


def restore(out, model, opt, scaler, config, cuda):
    folders = list(out.glob("checkpoint-[0-9]*"))
    if not folders:
        return []
    src = max(folders, key=lambda p: int(p.name.split("-")[-1]))
    state = torch.load(src / "state.pt", weights_only=True, map_location="cpu")
    rows = list(map(json.loads, (src / "metrics.jsonl").read_text().splitlines()))
    if (
        state["config"] != config
        or state["step"] != len(rows)
        or src.name != f"checkpoint-{len(rows)}"
        or any(r["step"] != i + 1 for i, r in enumerate(rows))
    ):
        raise ValueError("Resume configuration or history mismatch")
    weights = load_file(src / "adapter_model.safetensors")
    if weights.keys() != get_peft_model_state_dict(model).keys():
        raise ValueError("Adapter mismatch")
    set_peft_model_state_dict(model, weights)
    opt.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    fp32(model, opt)
    random.setstate(state["python"])
    torch.set_rng_state(state["rng"])
    if cuda:
        torch.cuda.set_rng_state(state["cuda"])
    for f in ["learning.png", "summary.json", "metrics.jsonl"]:
        shutil.copyfile(src / f, out / f)
    print("Restored group", len(rows))
    return rows
