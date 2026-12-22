"""Verify independently loadable, nonzero adapter files and their pinned base model."""

from pathlib import Path
import json
import sys
from safetensors import safe_open
import numpy as np

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
for name in ("grpo", "sft", "exposed"):
    path = root / name
    m = json.loads((path / "summary.json").read_text())
    if not m["updates"]:
        print(name, "no updates")
        continue
    folder = path / "adapter"
    config = json.loads((folder / "adapter_config.json").read_text())
    assert config["revision"] == m["revision"]
    assert config["base_model_name_or_path"] == "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    count = 0
    tensors = 0
    with safe_open(folder / "adapter_model.safetensors", framework="np") as data:
        for key in data.keys():
            t = data.get_tensor(key)
            assert np.isfinite(t).all() and np.any(t != 0), key
            count += t.size
            tensors += 1
    assert count == 540672 and tensors == 96
    print(name, count, "parameters in", tensors, "finite nonzero tensors")
