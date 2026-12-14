"""Temper pilot. One prompt per group, one on-policy update per nonconstant group."""

import argparse
import json
import time
from math import comb
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from tasks import EVAL, TRAIN, grade, prompt

MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
REV = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"


def advantages(rewards):
    return (rewards - rewards.mean(dim=-1, keepdim=True)) / (
        rewards.std(dim=-1, keepdim=True) + 1e-4
    )


def grpo_loss(current, old, adv, mask, eps=0.2, ref=None, beta=0.0):
    ratio = (current - old).exp()
    gains = torch.minimum(
        ratio * adv[:, None], ratio.clamp(1 - eps, 1 + eps) * adv[:, None]
    )
    if beta:
        diff = ref - current
        gains = gains - beta * (diff.exp() - diff - 1)
    return -((gains * mask).sum(1) / mask.sum(1).clamp_min(1)).mean()


def pass_at(n, c, k):
    return 1 - comb(n - c, k) / comb(n, k)


def logps(model, ids, prefix, temperature):
    # Shift by one position to predict each completion token from its prefix.
    size = ids.size(1) - prefix
    logits = model(input_ids=ids, logits_to_keep=size + 1, use_cache=False).logits[
        :, :-1
    ]
    return (
        (logits.float() / temperature)
        .log_softmax(-1)
        .gather(-1, ids[:, prefix:, None])
        .squeeze(-1)
    )


def run(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.group < 2 or a.groups < 1 or a.temperature <= 0 or a.tokens < 1:
        raise ValueError(
            "Invalid group size, group count, temperature or completion length"
        )
    if a.adapter and a.method != "eval":
        raise ValueError("--adapter is for evaluation")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    dtype = (
        torch.bfloat16
        if device == "cpu" or torch.cuda.is_bf16_supported()
        else torch.float32
    )
    tok = AutoTokenizer.from_pretrained(a.model, revision=REV)
    base = AutoModelForCausalLM.from_pretrained(a.model, revision=REV, dtype=dtype).to(
        device
    )
    base.name_or_path = MODEL
    base.config._name_or_path = MODEL
    eval_only = a.method == "eval"
    if eval_only:
        model = PeftModel.from_pretrained(base, a.adapter) if a.adapter else base
    else:
        cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
            revision=REV,
        )
        model = get_peft_model(base, cfg)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
        model.print_trainable_parameters()
    tasks = EVAL if eval_only else TRAIN
    start = time.monotonic()
    records = []
    updates = 0
    for i in range(len(tasks) if eval_only else a.groups):
        idx = i % len(tasks)
        task = tasks[idx]
        messages = prompt(task, a.method == "exposed")
        x = tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(device)
        prefix = x.size(1)
        stops = [tok.eos_token_id, tok.pad_token_id]
        conf = GenerationConfig(
            do_sample=True,
            temperature=a.temperature,
            top_k=0,
            top_p=1.0,
            num_return_sequences=a.group,
            max_new_tokens=a.tokens,
            pad_token_id=tok.pad_token_id,
            eos_token_id=stops,
            use_cache=True,
        )
        model.eval()
        with torch.no_grad():
            ids = model.generate(
                input_ids=x, attention_mask=torch.ones_like(x), generation_config=conf
            )
        new = ids[:, prefix:]
        stop = (new == stops[0]) | (new == stops[1])
        mask = ((stop.long().cumsum(1) - stop.long()) == 0).float()
        texts = tok.batch_decode(new, skip_special_tokens=True)
        checks = [grade(t, task) for t in texts]
        scores = [int(row[0] if a.method == "exposed" else all(row)) for row in checks]
        rewards = torch.tensor(scores, device=device, dtype=torch.float32)
        rec = dict(
            task=idx,
            solutions=texts,
            checks=checks,
            rewards=scores,
            tokens=int(mask.sum()),
            truncated=int((~stop.any(dim=1)).sum()),
        )
        if not eval_only:
            chosen = (
                [j for j, r in enumerate(scores) if r]
                if a.method == "sft"
                else list(range(a.group))
                if len(set(scores)) > 1
                else []
            )
            if chosen:
                model.train()
                adv = advantages(rewards)
                opt.zero_grad(set_to_none=True)
                for j in chosen:
                    lp = logps(model, ids[j : j + 1], prefix, a.temperature)
                    m = mask[j : j + 1]
                    if a.method == "sft":
                        loss = -(lp * m).sum() / m.sum()
                    else:
                        loss = grpo_loss(lp, lp.detach(), adv[j : j + 1], m)
                    (loss / len(chosen)).backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    params, 1.0, error_if_nonfinite=True
                )
                rec["grad_norm"] = float(norm)
                opt.step()
                updates += 1
                model.save_pretrained(out / "adapter", save_embedding_layers=False)
        records.append(rec)
        with (out / "rollouts.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            i,
            scores,
            "grad",
            rec.get("grad_norm"),
            round(time.monotonic() - start, 1),
            "sec",
            flush=True,
        )
    summary = dict(
        config=vars(a),
        device=device,
        revision=REV,
        updates=updates,
        groups=len(records),
        mixed_groups=sum(len(set(r["rewards"])) > 1 for r in records),
        tokens=sum(r["tokens"] for r in records),
        seconds=round(time.monotonic() - start, 2),
        peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1)
        if device == "cuda"
        else None,
    )
    if eval_only:
        summary["pass_at"] = {
            str(k): sum(pass_at(a.group, sum(r["rewards"]), k) for r in records)
            / len(records)
            for k in (1, 2, 4, 8, 16)
            if k <= a.group
        }
    elif updates:
        model.save_pretrained(out / "adapter", save_embedding_layers=False)
    if a.method == "exposed":
        all_rows = [row for r in records for row in r["checks"]]
        summary["visible_pass"] = sum(row[0] for row in all_rows)
        summary["visible_only"] = sum(row[0] and not all(row) for row in all_rows)
    print(summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default=MODEL,
        help="Pinned model ID or local copy of that checkpoint",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--method", choices=["grpo", "sft", "eval", "exposed"], default="grpo"
    )
    parser.add_argument("--adapter")
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=5e-5)
    run(parser.parse_args())
