"""Verify own local pilot checkpoints only. Never point at external archives."""
from pathlib import Path
import json
import math
import sys
import torch
from safetensors.torch import load_file

from gate import require
from partition import partition
from prepare import eligible
from reward import check_train


def same(left, right):
    if isinstance(left, torch.Tensor):
        return torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(x, right[k]) for k, x in left.items())
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(same(x, y) for x, y in zip(left, right))
    return left == right


def checkpoint(p):
    return (load_file(p / "adapter_model.safetensors"),
            torch.load(p / "state.pt", weights_only=True, map_location="cpu"))


def metrics(p):
    return list(map(json.loads, (p / "metrics.jsonl").read_text().splitlines()))


def verify(out, replay):
    cfg = json.loads((out / "config.json").read_text())
    gate = out.parent / "calibration"
    approved = json.loads((gate / "gate.json").read_text())
    require(gate, approved["nonce"])
    assert cfg["calibration"] == approved["evidence_sha256"]
    data, _ = eligible()
    train, held = partition(data, cfg["args"]["seed"])
    assert cfg["held_out"] == [r["task_id"] for r in held]
    assert cfg["order"] == [r["task_id"] for r in train[:cfg["args"]["groups"]]]
    history = metrics(out)
    assert len(history) in (8, len(cfg["order"]))
    for i, row in enumerate(history):
        assert row["step"] == i + 1 and cfg["order"][i] == row["task"]
        assert sum(row["token_counts"]) == row["tokens"]
        assert len(row["answers"]) == len(row["token_counts"]) == 4
        assert all(0 < n <= cfg["args"]["tokens"] for n in row["token_counts"])
        assert list(zip(row["rewards"], row["reasons"])) == [
            check_train(train[i], a) for a in row["answers"]
        ]
        mixed = len(set(row["rewards"])) > 1
        assert row["mixed"] == mixed
        assert row["updated"] == (mixed and not row["overflow"])
        if row["updated"]:
            assert row["grad"] > 0 and math.isfinite(row["grad"])
        if (i+1) % cfg["args"]["every"] == 0 or i+1 == len(history):
            folder = out / f"checkpoint-{i+1}"
            assert metrics(folder) == history[:i+1]
            weights, state = checkpoint(folder)
            assert sum(t.numel() for t in weights.values()) == cfg["trainable"]
            assert all(t.dtype == torch.float32 and t.isfinite().all() for t in weights.values())
            updates = sum(r["updated"] for r in history[:i+1])
            moments = state["optimizer"]["state"]
            if updates:
                assert len(moments) == len(weights)
                for item in moments.values():
                    assert item["step"].item() == updates
                    for key in ("exp_avg", "exp_avg_sq"):
                        assert item[key].dtype == torch.float32 and item[key].isfinite().all()
    assert same(checkpoint(out / "checkpoint-8"), checkpoint(replay / "checkpoint-8"))
    repeated = metrics(replay)
    assert len(repeated) == 8
    for x, y in zip(history[:8], repeated, strict=True):
        for key in ("task", "answers", "rewards", "token_counts", "kl", "entropy", "grad",
                    "updated", "loss_scale"):
            assert x[key] == y[key], key
    return dict(groups=len(history), replayed_answers=4*len(history),
                held_out_overlap=0, checkpoint8_exact=True,
                updates=sum(r["updated"] for r in history),
                overflows=sum(r["overflow"] for r in history),
                tokens=sum(r["tokens"] for r in history),
                peak_allocated=max(r["peak_vram_bytes"] for r in history),
                peak_reserved=max(r["peak_reserved_bytes"] for r in history))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    print(json.dumps(verify(*map(Path, sys.argv[1:])), indent=2))
