"""Exercise recovery.py on a random tiny Qwen model. Never loads experiment state."""
from pathlib import Path
import random
import tempfile

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

import recovery
from scripts.cuda_check import runtime
from learn import diagnose


def verify():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    runtime()
    random.seed(42)
    torch.manual_seed(42)
    config = {"seed": 42, "synthetic": True, "order": [7, 6, 2, 8, 9]}
    model = get_peft_model(
        Qwen2ForCausalLM(Qwen2Config(
            hidden_size=64, num_hidden_layers=1, num_attention_heads=4,
            num_key_value_heads=2, intermediate_size=128, vocab_size=32,
        )).half().cuda(),
        LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]),
    )
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", init_scale=256, growth_interval=2)
    rows = []

    def step(i):
        prompt = config["order"][i]
        tokens = torch.tensor([[prompt, random.randrange(32), int(torch.randint(32, (1,))),
                                int(torch.randint(32, (1,), device="cuda").item())]], device="cuda")
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(tokens).logits
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1),
                                                     tokens[:, 1:].flatten())
        assert logits.dtype == torch.float16
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        assert norm > 0
        scaler.step(opt)
        scaler.update()
        recovery.fp32(model, opt)
        return tokens, loss.item(), norm.item()

    def state():
        return [t.detach().clone() for p in params for t in
                (p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"], opt.state[p]["step"])]

    for i in range(4):
        step(i)
        # Minimal synthetic metrics for the checkpoint plot, never study data.
        rows.append(dict(step=i+1, rewards=[0, 1], updated=True, tokens=4,
                         entropy=1, kl=0, length=4, truncated=0, overflow=False))

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        recovery.save(root, model, opt, scaler, rows, diagnose(rows), config, True)
        before = state()
        scale = scaler.state_dict()
        inputs, loss, norm = step(4)
        after = state()
        assert any(not torch.equal(a, b) for a, b in zip(before[::4], after[::4]))
        opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0)
        scaler = torch.amp.GradScaler("cuda", init_scale=8)
        restored = recovery.restore(root, model, opt, scaler, config, True)
        assert restored == rows and scaler.state_dict() == scale
        assert all(torch.equal(x, y) for x, y in zip(before, state(), strict=True))
        replay, loss2, norm2 = step(len(restored))
        assert torch.equal(inputs, replay) and (loss, norm) == (loss2, norm2)
        assert all(torch.equal(x, y) for x, y in zip(after, state(), strict=True))
        print("Random tiny Qwen, seed 42, adapter parameters", sum(p.numel() for p in params))
        print("Restored scale", scale["scale"], "next synthetic prompt", replay.tolist())
        print("Step 5 loss", loss, "gradient norm", norm)
        print("Exact checkpoint and next-step replay passed")


if __name__ == "__main__":
    verify()
