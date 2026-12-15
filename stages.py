"""Post-calibration experiments. No training on the held-out split."""

from pathlib import Path
import os, sys, json, random, hashlib, time, gc, contextlib
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from peft import get_peft_model, LoraConfig
import recovery
from learn import forward, diagnose, write
from temper import MODEL, REV, advantages, grpo_loss
from prepare import eligible
from reward import messages, check_train
from passk import stats
from ingest import read
from gate import tokenizer_source
SEEDS = (17, 42, 91)
BUDGET = 8192
CAP = 192


def load(p):
    return json.loads(p.read_text())


def calibration(path):
    reports, history, summary = read(path)
    if not reports[-1]["passed"]:
        raise ValueError("Calibration failed")
    if history and (
        not summary["updates"] or len(set(sum(r["rewards"]) for r in history)) == 1
    ):
        raise ValueError("Flat initial run. Diagnose before proceeding.")
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def split(seed):
    rows, manifest = eligible()
    if manifest != load(Path("logs/split.json")):
        raise ValueError("split drift")
    from partition import partition

    # The pilot and comparison must exclude exactly the same tasks.
    return partition(rows, seed)


def quota(left):
    if left < 1:
        raise ValueError("budget exhausted")
    n = min(4, left)
    return n, min(CAP, left // n)


BIG = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
BIGREV = "2e1fd397ee46e1388853d2af2c993145b0f1098a"


def winner(report, digest):
    if (
        report["calibration"] != digest
        or tuple(report["seeds"]) != SEEDS
        or report["budget"] != BUDGET
    ):
        raise ValueError("Unmatched comparison")

    def metric(method):
        values = tuple(report["results"][method][k]["mean"] for k in ("1", "16"))
        if not all(0 <= v <= 1 for v in values):
            raise ValueError("invalid comparison")
        return values

    return max(["sft", "grpo"], key=metric)


def capacity(free, required):
    if free < required:
        raise MemoryError(
            "Insufficient free CUDA memory for probe or reserved headroom"
        )


def probe(tok, model, train, held, out, method):
    # Exercise full generated length for the longest prompt and a backward pass.
    device = model.device
    torch.cuda.reset_peak_memory_stats()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        maxp = max(
            tok.apply_chat_template(
                messages(r), add_generation_prompt=True, return_tensors="pt"
            ).size(1)
            for r in train + held
        )
        x = torch.ones((1, maxp), dtype=torch.long, device=device)
        with torch.no_grad():
            ids = model.generate(
                x,
                attention_mask=torch.ones_like(x),
                generation_config=GenerationConfig(
                    do_sample=True,
                    min_new_tokens=CAP,
                    max_new_tokens=CAP,
                    num_return_sequences=4,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                ),
            )
        z = ids[:1]
        with (
            model.disable_adapter(),
            torch.no_grad(),
            torch.autocast("cuda", dtype=torch.float16),
        ):
            ref, _ = forward(model, z, maxp)
        with torch.autocast("cuda", dtype=torch.float16):
            cur, _ = forward(model, z, maxp)
            loss = (
                -cur.mean()
                if method == "sft"
                else grpo_loss(
                    cur,
                    cur.detach(),
                    cur.new_ones(1),
                    torch.ones_like(cur),
                    ref=ref,
                    beta=0.04,
                )
            )
        loss.backward()
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not any(p.grad is not None for p in trainable):
            raise RuntimeError("No adapter gradients")
        headroom = sum(12 * p.numel() for p in trainable) + (256 << 20)
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        info = dict(
            max_prompt=maxp,
            completion=CAP,
            peak_bytes=torch.cuda.max_memory_allocated(),
            free_bytes=free,
            total_bytes=total,
            reserved_headroom=headroom,
        )
        write(out / "probe.json", info)
        model.zero_grad(set_to_none=True)
        capacity(free, headroom)


def scaling(root, digest, comparison):
    method = winner(load(comparison), digest)
    write(
        root / "selection.json",
        dict(
            method=method,
            revision=BIGREV,
            rule="highest validation pass@1 then pass@16 then SFT",
        ),
    )
    try:
        free, total = torch.cuda.mem_get_info()
        write(root / "memory.json", dict(free=free, total=total))
        capacity(free, 1536 << 20)
        result = experiment(root, method, SEEDS[0], digest, scale=True)
        write(root / "scaled.json", stats({method: {SEEDS[0]: result["outcomes"]}}))
        (root / "aborted.json").unlink(missing_ok=True)
    except (torch.cuda.OutOfMemoryError, MemoryError) as e:
        write(
            root / "aborted.json",
            dict(reason=str(e), peak_bytes=torch.cuda.max_memory_allocated()),
        )
        print("Scaling stopped for memory. See aborted.json.")


def setup(scale):
    if scale:
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training

        tok = AutoTokenizer.from_pretrained(tokenizer_source(BIG, BIGREV), revision=BIGREV)
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        base = AutoModelForCausalLM.from_pretrained(
            BIG,
            revision=BIGREV,
            dtype=torch.float16,
            device_map={"": 0},
            quantization_config=config,
        )
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    else:
        tok = AutoTokenizer.from_pretrained(tokenizer_source(MODEL, REV), revision=REV)
        base = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REV, dtype=torch.float16
        ).to("cuda")
    model = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=16,
            lora_dropout=0,
            target_modules=["q_proj", "v_proj"],
        ),
    )
    return tok, model.eval()


def sample(model, tok, r, n, limit, visible=False):
    msg = messages(r)
    if visible:
        msg[-1]["content"] += "\nExample test:\n" + r["test_list"][0]
    x = tok.apply_chat_template(
        msg, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    cfg = GenerationConfig(
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        max_new_tokens=limit,
        num_return_sequences=n,
        pad_token_id=tok.pad_token_id,
        eos_token_id=[tok.eos_token_id, tok.pad_token_id],
    )
    with torch.no_grad():
        ids = model.generate(
            x, attention_mask=torch.ones_like(x), generation_config=cfg
        )
    y = ids[:, x.size(1) :]
    stop = (y == tok.eos_token_id) | (y == tok.pad_token_id)
    mask = ((stop.long().cumsum(1) - stop.long()) == 0).float()
    return (
        ids,
        x.size(1),
        mask,
        tok.batch_decode(y, skip_special_tokens=True),
        int((~stop.any(1)).sum()),
    )


def update(model, opt, scaler, ids, prefix, mask, scores, method):
    opt.zero_grad(set_to_none=True)
    n = len(scores)
    sft = method == "sft"
    train = n == 4 and (sum(scores) > 0 if sft else len(set(scores)) > 1)
    adv = (
        advantages(torch.tensor(scores, device=ids.device, dtype=torch.float32))
        if n > 1
        else None
    )
    kl = entropy = 0.0
    grad = None
    overflow = False
    for j in range(n):
        z = ids[j : j + 1]
        m = mask[j : j + 1]
        with (
            torch.no_grad(),
            model.disable_adapter(),
            torch.autocast("cuda", dtype=torch.float16, enabled=ids.is_cuda),
        ):
            ref, _ = forward(model, z, prefix)
        use = train and (not sft or bool(scores[j]))
        with (
            torch.set_grad_enabled(use),
            torch.autocast("cuda", dtype=torch.float16, enabled=ids.is_cuda),
        ):
            cur, ent = forward(model, z, prefix)
            if use:
                if sft:
                    loss = -(cur * m).sum() / m.sum() / sum(scores)
                else:
                    loss = (
                        grpo_loss(
                            cur, cur.detach(), adv[j : j + 1], m, ref=ref, beta=0.04
                        )
                        / n
                    )
        diff = ref - cur.detach()
        kl += float(((diff.exp() - diff - 1) * m).sum())
        entropy += float((ent * m).sum())
        if use:
            if not torch.isfinite(loss):
                raise ArithmeticError("loss")
            scaler.scale(loss).backward()
    if train:
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        overflow = not bool(torch.isfinite(norm))
        if not overflow:
            grad = float(norm)
            scaler.step(opt)
        scaler.update()
    return dict(
        updated=train and not overflow,
        grad=grad,
        overflow=overflow,
        entropy=entropy / int(mask.sum()),
        kl=kl / int(mask.sum()),
    )


def rewards(r, texts, method):
    if method not in ("weak", "hidden"):
        return [check_train(r, t)[0] for t in texts], {}
    tests = r["test_list"]
    # The last assertion is withheld from *both* training policies.
    training = tests[:1] if method == "weak" else tests[:-1]
    score = lambda cases: [check_train(dict(r, test_list=cases), t)[0] for t in texts]
    a, b = score(training), score(tests[-1:])
    return a, dict(
        heldout=b,
        gap=(sum(a) - sum(b)) / len(a),
        visible=training if method == "weak" else [],
    )


def gap_report(rows):
    pairs = [
        (a, b)
        for row in rows
        for a, b in zip(row["rewards"], row["heldout"], strict=True)
    ]
    reward = sum(a for a, b in pairs) / len(pairs)
    held = sum(b for a, b in pairs) / len(pairs)
    suspects = [
        dict(task=row["task"], step=row["step"], answer=t, visible=row["visible"])
        for row in rows
        for a, b, t in zip(row["rewards"], row["heldout"], row["answers"], strict=True)
        if a and not b
    ]
    return dict(
        train_reward=reward,
        held_out_pass=held,
        gap=reward - held,
        count=len(pairs),
        suspects=suspects,
    )


def hacking(root, digest):
    summary = {}
    for method in ["hidden", "weak"]:
        experiment(root, method, SEEDS[0], digest)
        rows = list(
            map(
                json.loads,
                (root / f"{method}-{SEEDS[0]}" / "metrics.jsonl")
                .read_text()
                .splitlines(),
            )
        )
        report = gap_report(rows)
        write(root / (method + "-suspects.json"), report.pop("suspects"))
        summary[method] = report
        write(root / "gaps.json", summary)
        gc.collect()
        torch.cuda.empty_cache()


def step(model, tok, opt, scaler, r, method, left, i, profile=False):
    n, limit = quota(left)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with (
        torch.profiler.record_function("rollout")
        if profile
        else contextlib.nullcontext()
    ):
        with model.disable_adapter() if method == "sft" else contextlib.nullcontext():
            ids, prefix, mask, texts, truncated = sample(
                model, tok, r, n, limit, method == "weak"
            )
    torch.cuda.synchronize()
    generated = time.perf_counter()
    with (
        torch.profiler.record_function("verification")
        if profile
        else contextlib.nullcontext()
    ):
        scores, extra = rewards(r, texts, method)
    torch.cuda.synchronize()
    before = time.perf_counter()
    with (
        torch.profiler.record_function("policy_update")
        if profile
        else contextlib.nullcontext()
    ):
        details = update(model, opt, scaler, ids, prefix, mask, scores, method)
    torch.cuda.synchronize()
    end = time.perf_counter()
    tokens = int(mask.sum())
    return dict(
        step=i + 1,
        task=r["task_id"],
        answers=texts,
        rewards=scores,
        tokens=tokens,
        truncated=truncated,
        length=tokens / n,
        rollout_s=generated - start,
        score_s=before - generated,
        update_s=end - before,
        tokens_s=tokens / (generated - start),
        peak_vram_bytes=torch.cuda.max_memory_allocated(),
        **details,
        **extra,
    )


def evaluate(model, tok, held, out, seed):
    # Independent deterministic RNG for each problem and batch, including after restart.
    results = {}
    for i, r in enumerate(held):
        f = out / f"eval-{r['task_id']}.json"
        if not f.exists():
            answers = []
            tokens = 0
            for b in range(4):
                torch.manual_seed(seed * 10000 + i * 4 + b)
                _, _, mask, texts, _ = sample(model, tok, r, 4, CAP)
                answers.extend(texts)
                tokens += int(mask.sum())
            write(
                f,
                dict(
                    id=r["task_id"],
                    answers=answers,
                    tokens=tokens,
                    passed=[check_train(r, t)[0] for t in answers],
                ),
            )
        obj = load(f)
        if obj["id"] != r["task_id"] or len(obj["passed"]) != 16:
            raise ValueError("invalid evaluation")
        results[str(r["task_id"])] = obj["passed"]
    return results


def timing(row):
    if not row["updated"]:
        raise ValueError("No successful optimization")
    total = sum(row[k] for k in ("rollout_s", "score_s", "update_s"))
    return dict(
        rollout_s=row["rollout_s"],
        update_s=row["update_s"],
        verification_s=row["score_s"],
        rollout_fraction=row["rollout_s"] / total,
        update_fraction=row["update_s"] / total,
        verification_fraction=row["score_s"] / total,
        peak_allocated_bytes=row["peak_vram_bytes"],
        generation_tokens_per_second=row["tokens"] / row["rollout_s"],
        step_tokens_per_second=row["tokens"] / total,
    )


def profile_step(root, digest):
    seed = SEEDS[0]
    plan = dict(seed=seed, calibration=digest, revision=REV)
    if (root / "plan.json").exists() and load(root / "plan.json") != plan:
        raise ValueError("Profile configuration mismatch")
    write(root / "plan.json", plan)
    if (root / "timing.json").exists():
        return
    train, _ = split(seed)
    torch.manual_seed(seed)
    tok, model = setup(False)
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", init_scale=256)
    for i, r in enumerate(train[:32]):
        skipped = root / f"skip-{i}.json"
        if skipped.exists():
            continue
        torch.manual_seed(seed + i)
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            profile_memory=True,
        ) as prof:
            row = step(model, tok, opt, scaler, r, "grpo", 4 * CAP, i, True)
        if row["overflow"]:
            raise RuntimeError("Loss scaler overflow. No usable step.")
        if not row["updated"]:
            write(skipped, row)
            continue
        prof.export_chrome_trace(str(root / "step.json"))
        (root / "operators.txt").write_text(
            prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=50)
        )
        write(root / "raw.json", row)
        write(root / "timing.json", timing(row))
        return
    raise RuntimeError("No mixed-reward group. No policy update to profile.")


def experiment(root, method, seed, digest, scale=False, profile=False):
    out = root / f"{method}-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    train, held = split(seed)
    cfg = dict(
        method=method,
        seed=seed,
        budget=BUDGET,
        cap=CAP,
        scale=scale,
        profile=profile,
        calibration=digest,
        train=[r["task_id"] for r in train],
        held=[r["task_id"] for r in held],
    )
    if (out / "plan.json").exists() and load(out / "plan.json") != cfg:
        raise ValueError("Resume plan mismatch")
    write(out / "plan.json", cfg)
    if (
        (out / "done.json").exists()
        and (out / "live/summary.json").exists()
        and "live" in load(out / "done.json")
    ):
        return load(out / "done.json")
    torch.manual_seed(seed)
    random.seed(seed)
    tok, model = setup(scale)
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    if scale:
        probe(tok, model, train, held, out, method)
    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", init_scale=256)
    rows = recovery.restore(out, model, opt, scaler, cfg, True)
    target = 0 if method == "base" else BUDGET
    used = sum(x["tokens"] for x in rows)
    while used < target:
        i = len(rows)
        row = step(
            model, tok, opt, scaler, train[i % len(train)], method, target - used, i
        )
        rows.append(row)
        used += row["tokens"]
        print(method, seed, i + 1, used, row["rewards"], flush=True)
        if method in ("weak", "hidden"):
            write(out / "gap-progress.json", gap_report(rows))
        if len(rows) % 4 == 0 or used == target:
            recovery.save(out, model, opt, scaler, rows, diagnose(rows), cfg, True)
    if used != target:
        raise ValueError("budget drift")
    if rows and (
        not any(x["updated"] for x in rows)
        or len(set(sum(x["rewards"]) for x in rows)) == 1
    ):
        write(out / "diagnosis.json", diagnose(rows))
        raise RuntimeError("No signal. Review diagnosis before continuing.")
    ev = evaluate(model, tok, held, out, seed)
    import subprocess
    from lcb_generate import generate, prompts

    live = out / "live"
    identity = f"{BIGREV if scale else REV}/{method}/{seed}/{digest}"
    generate(model, tok, prompts(), live, identity, batch=2 if scale else 4)
    subprocess.run([sys.executable, "live_eval.py", str(live)], check=True)
    result = dict(
        live=load(live / "summary.json"),
        training_tokens=used,
        evaluation_tokens=sum(load(p)["tokens"] for p in out.glob("eval-*.json")),
        outcomes=ev,
    )
    write(out / "done.json", result)
    return result


def compare(root, digest):
    samples = {}
    for method in ["base", "sft", "grpo"]:
        samples[method] = {}
        for seed in SEEDS:
            result = experiment(root, method, seed, digest)
            if result["training_tokens"] != (0 if method == "base" else BUDGET):
                raise ValueError("unmatched budget")
            samples[method][seed] = result["outcomes"]
            gc.collect()
            torch.cuda.empty_cache()
    report = stats(samples)
    write(
        root / "comparison.json",
        dict(calibration=digest, results=report, seeds=SEEDS, budget=BUDGET),
    )
    import matplotlib.pyplot as plt

    for name, values in report.items():
        plt.plot([1, 4, 8, 16], [x["mean"] for x in values.values()], "o-", label=name)
    plt.legend()
    plt.xlabel("k")
    plt.ylabel("Held-out MBPP validation pass@k")
    plt.ylim(0, 1)
    plt.savefig(root / "passk.png")


if __name__ == "__main__":
    stage, archive, dest = sys.argv[1:4]
    digest = calibration(archive)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required after calibration")
    root = Path(dest)
    root.mkdir(exist_ok=True)
    if stage == "profile":
        profile_step(root, digest)
    elif stage == "scale":
        scaling(root, digest, Path(sys.argv[4]))
    elif stage == "hack":
        hacking(root, digest)
    elif stage == "compare":
        compare(root, digest)
    else:
        raise ValueError(stage)
