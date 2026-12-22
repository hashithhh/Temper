"""First GPU gate. No downstream run is started automatically."""

import argparse, random, time, json, sys, platform, subprocess, math
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from peft import LoraConfig, get_peft_model
from temper import MODEL, REV, advantages, grpo_loss
from prepare import eligible
from reward import messages, check_train, SYSTEM
from contextlib import nullcontext


def write(p, x):
    p = p if isinstance(p, Path) else Path(p)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=2, allow_nan=False))
    tmp.replace(p)


def forward(model, ids, prefix):
    n = ids.size(1) - prefix
    x = (
        model(input_ids=ids, use_cache=False, logits_to_keep=n + 1)
        .logits[:, :-1]
        .float()
    )
    lp = x.log_softmax(-1)
    return lp.gather(-1, ids[:, prefix:, None]).squeeze(-1), -(
        lp.detach().exp() * lp.detach()
    ).sum(-1)


def diagnose(rows):
    r = np.array([np.mean(x["rewards"]) for x in rows])
    half = len(r) // 2
    diff = float(r[-half:].mean() - r[:half].mean()) if half else None
    mixed = sum(len(set(x["rewards"])) > 1 for x in rows)
    lengths = sum(x["truncated"] for x in rows)
    answers = sum(len(x["rewards"]) for x in rows)
    notes = []
    if diff is None:
        notes.append("Smoke only. Insufficient observations.")
    elif diff <= 0:
        if r.mean() < 0.1:
            notes.append(
                "Sparse reward. Inspect test failures and simplify prompts first."
            )
        if mixed < len(rows) / 4:
            notes.append(
                "Few mixed groups. Check task difficulty and try larger groups under a fixed budget."
            )
        if lengths > answers / 4:
            notes.append("Frequent truncation. Review the generation cap.")
        if any(x["overflow"] for x in rows):
            notes.append("Skipped updates. Investigate loss scaling and learning rate.")
        if mixed:
            notes.append(
                "Compare KL and gradient norms. Test a lower LR if drift is high or higher LR if drift is negligible. No LR effect inferred."
            )
        if not notes:
            notes.append("Inspect the reward distribution before further training.")
    return dict(
        groups=len(rows),
        answers=answers,
        tokens=sum(x["tokens"] for x in rows),
        updates=sum(x["updated"] for x in rows),
        mixed=mixed,
        mixed_fraction=mixed / len(rows),
        truncated=lengths,
        mean_reward=float(r.mean()),
        second_minus_first=diff,
        diagnostics=notes,
        gate="pause for diagnosis"
        if notes
        else "review trend and held-out evaluation before claiming gains",
    )


def main(a):
    import recovery, os
    from gate import require, tokenizer_source

    require(Path(a.out).parent / "calibration", os.environ.get("TEMPER_NONCE"))
    if a.model != MODEL or a.every < 1:
        raise ValueError("Invalid model or cadence")
    cuda = not a.cpu_smoke
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("Choose a GPU runtime")
    dev = "cuda" if cuda else "cpu"
    torch.set_num_threads(3)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    rows, split = eligible()
    assert split == json.loads(Path("logs/split.json").read_text())
    verified = [
        json.loads(l)["id"]
        for l in Path("logs/oracles.jsonl").read_text().splitlines()
        if json.loads(l)["ok"]
    ]
    assert [r["task_id"] for r in rows] == verified
    from partition import partition
    rows, held = partition(rows, a.seed)
    if a.groups > len(rows):
        raise ValueError("Too many groups")
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    gate = json.loads((out.parent / "calibration/gate.json").read_text())
    run_config = dict(
        args=vars(a),
        revision=REV,
        device=torch.cuda.get_device_name(0) if cuda else "cpu",
        precision="fp16" if cuda else "fp32",
        torch=torch.__version__,
        python=platform.python_version(),
        held_out=[x["task_id"] for x in held],
        order=[x["task_id"] for x in rows[: a.groups]],
        calibration=gate["evidence_sha256"],
        system_prompt=SYSTEM,
    )
    from importlib.metadata import distributions

    tok = AutoTokenizer.from_pretrained(tokenizer_source(a.model, REV), revision=REV)
    base = AutoModelForCausalLM.from_pretrained(
        a.model, revision=REV, dtype=torch.float16 if cuda else torch.float32
    ).to(dev)
    base.name_or_path = MODEL
    base.config._name_or_path = MODEL
    model = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            revision=REV,
        ),
    )
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    assert all(p.dtype == torch.float32 for p in params)
    run_config["trainable"] = sum(p.numel() for p in params)
    if run_config["trainable"] != 540672 or any(
        p.requires_grad and "lora_" not in name for name, p in model.named_parameters()
    ):
        raise ValueError("Unexpected trainable parameters")
    print("Trainable LoRA parameters", run_config["trainable"], flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda, init_scale=256)

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def amp():
        return torch.autocast("cuda", dtype=torch.float16) if cuda else nullcontext()

    cfg = GenerationConfig(
        do_sample=True,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        max_new_tokens=a.tokens,
        num_return_sequences=4,
        pad_token_id=tok.pad_token_id,
        eos_token_id=[tok.eos_token_id, tok.pad_token_id],
    )
    config = dict(
        revision=REV,
        calibration=gate["evidence_sha256"],
        system_prompt=SYSTEM,
        options={k: v for k, v in vars(a).items() if k != "out"},
        order=[r["task_id"] for r in rows[: a.groups]],
    )
    history = recovery.restore(out, model, opt, scaler, config, cuda)
    write(out / "config.json", run_config)
    (out / "versions.txt").write_text(
        "\n".join(sorted(d.name + "==" + d.version for d in distributions())) + "\n"
    )
    if not history:
        (out / "metrics.jsonl").write_text("")

    def flat():
        return len(history) >= 8 and (
            not any(t["updated"] for t in history)
            or len(set(sum(t["rewards"]) for t in history)) == 1
        )

    if flat():
        return
    for i, r in enumerate(rows[: a.groups]):
        if i < len(history):
            continue
        x = tok.apply_chat_template(
            messages(r), add_generation_prompt=True, return_tensors="pt"
        ).to(dev)
        if x.shape[1] > 512:
            raise ValueError("Oversize training prompt")
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        model.eval()
        profile = (
            torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
            if i == 1
            else None
        )
        sync()
        start = time.perf_counter()
        with torch.no_grad(), amp():
            ids = model.generate(
                x, attention_mask=torch.ones_like(x), generation_config=cfg
            )
        sync()
        before_score = time.perf_counter()
        suffix = ids[:, x.size(1) :]
        stop = (suffix == tok.eos_token_id) | (suffix == tok.pad_token_id)
        mask = ((stop.long().cumsum(1) - stop.long()) == 0).float()
        texts = tok.batch_decode(suffix, skip_special_tokens=True)
        scores, kinds = zip(*(check_train(r, t) for t in texts))
        adv = advantages(torch.tensor(scores, dtype=torch.float32, device=dev))
        mixed = len(set(scores)) > 1
        sync()
        if profile:
            profile.start()
        before_update = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        kl = entropy = 0.0
        grad = None
        overflow = False
        for j in range(4):
            z = ids[j : j + 1]
            m = mask[j : j + 1]
            with torch.no_grad(), model.disable_adapter(), amp():
                ref, _ = forward(model, z, x.size(1))
            with torch.set_grad_enabled(mixed), amp():
                cur, ent = forward(model, z, x.size(1))
                loss = grpo_loss(
                    cur, cur.detach(), adv[j : j + 1], m, ref=ref, beta=a.beta
                )
            if not torch.isfinite(loss):
                raise ArithmeticError("nonfinite loss")
            d = ref - cur.detach()
            kl += float(((d.exp() - d - 1) * m).sum())
            entropy += float((ent * m).sum())
            if mixed:
                scaler.scale(loss / 4).backward()
        if mixed:
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(norm):
                grad = float(norm)
            else:
                overflow = True
            if not overflow:
                scaler.step(opt)
            scaler.update()
        sync()
        end = time.perf_counter()
        if profile:
            profile.stop()
            (out / "step2-profile.txt").write_text(
                profile.key_averages().table(
                    sort_by="self_cpu_time_total", row_limit=40
                )
            )
        nt = int(mask.sum())
        row = dict(
            step=i + 1,
            task=r["task_id"],
            answers=texts,
            rewards=scores,
            reward_mean=float(np.mean(scores)),
            reward_std=float(np.std(scores, ddof=1)),
            mixed=mixed,
            token_counts=mask.sum(dim=1).long().tolist(),
            prompt_tokens=x.shape[1],
            reasons=kinds,
            tokens=nt,
            length=nt / 4,
            entropy=entropy / nt,
            kl=kl / nt,
            grad=grad,
            overflow=overflow,
            updated=mixed and not overflow,
            truncated=int((~stop.any(1)).sum()),
            rollout_s=before_score - start,
            score_s=before_update - before_score,
            update_s=end - before_update,
            tokens_s=nt / (before_score - start),
            end_to_end_tokens_s=nt / (end - start),
            loss_scale=scaler.get_scale(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved() if cuda else None,
            peak_vram_bytes=torch.cuda.max_memory_allocated() if cuda else None,
        )
        with (out / "metrics.jsonl").open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        history.append(row)
        write(out / "summary.json", diagnose(history))
        print(i + 1, r["task_id"], scores, grad, flush=True)
        if (i + 1) % a.every == 0 or i + 1 == a.groups or flat():
            recovery.save(
                out, model, opt, scaler, history, diagnose(history), config, cuda
            )
            if os.getenv("TEMPER_PAUSE_AFTER") == str(i + 1):
                print("Paused after complete checkpoint", i + 1, flush=True)
                return
        if flat():
            print("Flat rewards or no updates. Stop for diagnosis.")
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--every", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--groups", type=int, default=32)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--beta", type=float, default=0.04)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--out", default="results/learning")
    p.add_argument("--cpu-smoke", action="store_true")
    main(p.parse_args())
