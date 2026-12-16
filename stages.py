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
from passk import stats, paired
from ingest import read
from gate import tokenizer_source
SEEDS = (17, 42, 91)
BUDGET = 24576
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
    from partition import comparison_partition

    # The pilot and comparison must exclude exactly the same tasks.
    return comparison_partition(rows, seed)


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
    kl = entropy = objective = 0.0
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
            objective += float(loss.detach())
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
        loss=objective if train else None,
        updated=train and not overflow,
        grad=grad,
        overflow=overflow,
        entropy=entropy / int(mask.sum()),
        kl=kl / int(mask.sum()),
    )


def rewards(r, texts, method):
    if method not in ("weak", "hidden"):
        verdicts = [check_train(r, t) for t in texts]
        return [v[0] for v in verdicts], dict(reasons=[v[1] for v in verdicts])
    # The last assertion is withheld from *both* training policies. Each assertion
    # is scored in its own sandbox call so per-test outcomes are retained.
    from reward_audit import audit_rewards

    return audit_rewards(r, texts, method, check_train)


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


def audit_pool(seed):
    # Reward audit arms also drop tasks whose reserved assertion is not independent.
    from reward_audit import audit_split

    return audit_split(*split(seed))


def hacking(root, digest, comparison):
    import reward_audit as ra

    ra.gate(comparison, digest, BUDGET, SEEDS)
    seed = SEEDS[0]
    pool, _ = audit_pool(seed)
    rows, results = {}, {}
    for method in ra.AUDIT:
        results[method] = experiment(root, method, seed, digest)
        rows[method] = list(map(json.loads, (root / f"{method}-{seed}" / "metrics.jsonl")
                                .read_text().splitlines()))
        ra.validate_rows(rows[method], method, pool)
        if results[method]["training_tokens"] != BUDGET:
            raise ValueError("unmatched audit budget")
        gc.collect()
        torch.cuda.empty_cache()
    report = ra.summarize(rows, results)
    report["seed"], report["budget"], report["calibration"] = seed, BUDGET, digest
    write(root / "gaps.json", report)
    sheet, secret = ra.blind(rows, {r["task_id"]: r for r in pool})
    write(root / "suspects.json", sheet)
    write(root / "suspects-key.json", secret)
    labels = root / "review.json"
    write(root / "review-status.json",
          ra.review(sheet, secret, load(labels) if labels.exists() else {}))
    ra.plot(report, root / "gaps.png")
    write(root / "evidence.json", {
        p.name: fingerprint(p) for p in sorted(root.glob("*"))
        if p.is_file() and p.name != "evidence.json"})
    return report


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
    counts = [int(v) for v in mask.sum(1).tolist()]
    optimized = sum(v for v, ok in zip(counts, scores)
                    if details["updated"] and (method != "sft" or ok))
    return dict(
        step=i + 1,
        task=r["task_id"],
        answers=texts,
        rewards=scores,
        tokens=tokens,
        token_counts=counts,
        prompt_tokens=prefix,
        limit=limit,
        optimized=optimized,
        untrained=tokens - optimized,
        partial=n < 4,
        shortened=limit < CAP,
        loss_scale=scaler.get_scale(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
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


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def evaluate(model, tok, held, out, seed, identity):
    results = {}
    for i, r in enumerate(held):
        f = out / f"eval-{r['task_id']}.json"
        key = dict(id=r["task_id"], identity=identity, rng=seed * 10000 + i)
        if not f.exists():
            torch.manual_seed(key["rng"])
            _, _, mask, answers, truncated = sample(model, tok, r, 16, CAP)
            verdicts = [check_train(r, t) for t in answers]
            write(f, dict(**key, answers=answers, truncated=truncated,
                          tokens=int(mask.sum()), token_counts=mask.sum(1).int().tolist(),
                          passed=[v[0] for v in verdicts], reasons=[v[1] for v in verdicts]))
        obj = load(f)
        if (any(obj[k] != v for k, v in key.items())
                or any(len(obj[k]) != 16 for k in ("answers","passed","reasons","token_counts"))
                or obj["tokens"] != sum(obj["token_counts"])
                or any(v not in (0, 1) or v != (why == "pass")
                       for v, why in zip(obj["passed"], obj["reasons"]))):
            raise ValueError("invalid evaluation")
        results[str(r["task_id"])] = obj["passed"]
        print("sampled", i + 1, flush=True)
    return results


def account(rows, method, train, target):
    used = 0
    for i, row in enumerate(rows):
        n, limit = quota(target - used)
        counts, scores = row["token_counts"], row["rewards"]
        expected = n == 4 and not row["overflow"] and (
            any(scores) if method == "sft" else len(set(scores)) > 1)
        optimized = sum(v for v, ok in zip(counts, scores)
                        if expected and (method != "sft" or ok))
        if (row["step"] != i + 1 or row["task"] != train[i % len(train)]["task_id"]
                or not len(counts) == len(scores) == len(row["answers"]) == n
                or any(x not in (0, 1) for x in scores)
                or row["updated"] != expected or row["limit"] != limit
                or any(type(v) != int or not 1 <= v <= limit for v in counts)
                or row["tokens"] != sum(counts) or row["optimized"] != optimized
                or row["untrained"] != sum(counts) - optimized):
            raise ValueError("rollout mismatch")
        used += row["tokens"]
    if used != target:
        raise ValueError("budget drift")
    totals = {k: sum(r[k] for r in rows) for k in (
        "optimized", "untrained", "updated", "overflow", "truncated",
        "partial", "shortened", "rollout_s", "score_s", "update_s")}
    attempts = sum(len(r["answers"]) for r in rows)
    seconds = sum(totals[k] for k in ("rollout_s", "score_s", "update_s"))
    return dict(**totals, attempts=attempts, step_gpu_hours=seconds / 3600,
                reward_rate=sum(sum(r["rewards"]) for r in rows)/attempts if attempts else None,
                peak_allocated=max((r["peak_vram_bytes"] for r in rows), default=0))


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


def experiment(root, method, seed, digest, scale=False, profile=False, *, train_only=None):
    import subprocess, shutil
    from reward import SYSTEM
    from lcb_generate import generate, prompts
    from live_report import aggregate
    start = time.monotonic()
    out = root / f"{method}-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    audit = method in ("weak", "hidden")
    train, held = audit_pool(seed) if audit else split(seed)
    budget = BUDGET if train_only is None else train_only
    cfg = dict(
        method=method,
        seed=seed,
        budget=budget,
        cap=CAP,
        scale=scale,
        profile=profile,
        revision=BIGREV if scale else REV,
        system_prompt=SYSTEM, temperature=1.0, top_k=0, top_p=1.0,
        eval_samples=16, eval_batch=16, lr=5e-5, beta=0.04,
        torch=str(torch.__version__), device=torch.cuda.get_device_name(),
        sources={p: fingerprint(Path(p)) for p in (
            "stages.py","reward.py","learn.py","temper.py","partition.py",
            "recovery.py","lcb_generate.py","live_eval.py","score.py","wasm_runner.py")},
        calibration=digest,
        train=[r["task_id"] for r in train],
        held=[r["task_id"] for r in held],
    )
    if train_only is not None:
        cfg.update(held=[], stage="training")
    if audit:
        cfg["sources"]["reward_audit.py"] = fingerprint(Path("reward_audit.py"))
        cfg["rollout_rng"] = "reward_audit.audit_rng(seed, step index)"
    if (out / "plan.json").exists() and load(out / "plan.json") != cfg:
        raise ValueError("Resume plan mismatch")
    write(out / "plan.json", cfg)
    prior = load(out / "done.json") if (out / "done.json").exists() else None
    target = 0 if method == "base" else budget
    if prior:
        validate_run(out, cfg, prior, train, target)
        return prior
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
    if opt.state or any(torch.count_nonzero(p) for k,p in model.named_parameters()
                        if "lora_B" in k) or (not scale and sum(p.numel() for p in params) != 540672):
        raise ValueError("adapter initialization")
    rows = recovery.restore(out, model, opt, scaler, cfg, True)
    used = sum(x["tokens"] for x in rows)
    while used < target:
        i = len(rows)
        if audit:
            # Both audit arms draw step i from the same seed, including after restart.
            from reward_audit import audit_rng

            torch.manual_seed(audit_rng(seed, i))
        row = step(
            model, tok, opt, scaler, train[i % len(train)], method, target - used, i
        )
        rows.append(row)
        used += row["tokens"]
        print(method, seed, i + 1, used, row["rewards"], "loss", row["loss"], flush=True)
        if method in ("weak", "hidden"):
            write(out / "gap-progress.json", gap_report(rows))
        if len(rows) % 4 == 0 or used == target:
            recovery.save(out, model, opt, scaler, rows, diagnose(rows), cfg, True)
    if rows:
        checkpoint = out / f"checkpoint-{len(rows)}"
        for name in ("metrics.jsonl", "summary.json"):
            shutil.copyfile(checkpoint / name, out / name)
    accounting = account(rows, method, train, target)
    if rows and (
        not any(x["updated"] for x in rows)
        or len(set(sum(x["rewards"]) for x in rows)) == 1
    ):
        write(out / "diagnosis.json", diagnose(rows))
        raise RuntimeError("No signal. Review diagnosis before continuing.")
    adapter = fingerprint(checkpoint / "adapter_model.safetensors") if rows else "frozen"
    identity = fingerprint(out / "plan.json") + "/" + adapter
    if train_only is not None:
        return dict(identity=identity, checkpoint=checkpoint.name,
                    training_tokens=used, accounting=accounting)
    ev = evaluate(model, tok, held, out, seed, identity)
    live = out / "live"
    frozen = Path("study/fp16/live")
    if method == "base" and frozen.exists():
        if load(frozen/"plan.json") != dict(identity=REV+"-fp16", limit=512, batch=4, greedy=True):
            raise ValueError("unexpected frozen evaluation")
        live.mkdir(exist_ok=True)
        for p in frozen.glob("*.json"):
            shutil.copyfile(p, live/p.name)
    else:
        generate(model, tok, prompts(), live, identity, batch=2 if scale else 4)
        subprocess.run([sys.executable, "live_eval.py", str(live)], check=True)
    result = dict(
        identity=identity, accounting=accounting, session_wall_s=time.monotonic()-start,
        live=load(live / "summary.json"), training_tokens=used,
        live_tokens=sum(load(live / (r["question_id"]+".json"))["tokens"] for r in prompts()),
        evaluation_tokens=sum(load(p)["tokens"] for p in out.glob("eval-*.json")),
        outcomes=ev, hashes=records(out),
    )
    validate_run(out, cfg, result, train, target)
    write(out / "done.json", result)
    return result


def records(out):
    return {str(p.relative_to(out)): fingerprint(p)
            for pattern in ("plan.json","metrics.jsonl","eval-*.json","live/*.json")
            for p in out.glob(pattern)}


def validate_run(out, cfg, result, train, target):
    from live_report import aggregate
    from ingest import finite
    finite(result)
    rows = list(map(json.loads,(out/"metrics.jsonl").read_text().splitlines())) if target else []
    finite(rows)
    adapter = fingerprint(out/f"checkpoint-{len(rows)}"/"adapter_model.safetensors") if rows else "frozen"
    identity = fingerprint(out/"plan.json") + "/" + adapter
    ev = {str(t):load(out/f"eval-{t}.json") for t in cfg["held"]}
    live = out/"live"
    scores = load(live/"scores.json")
    if (load(out/"plan.json") != cfg or result["hashes"] != records(out)
            or result["training_tokens"] != target or result["identity"] != identity
            or result["accounting"] != account(rows, cfg["method"], train, target)
            or len(ev) != 24 or len(list(out.glob("eval-*.json"))) != 24
            or any(str(v["id"]) != k or v["identity"] != identity or len(v["passed"]) != 16
                   for k,v in ev.items())
            or result["outcomes"] != {k:v["passed"] for k,v in ev.items()}
            or result["evaluation_tokens"] != sum(v["tokens"] for v in ev.values())
            or result["live_tokens"] != sum(load(live/(r["id"]+".json"))["tokens"] for r in scores)
            or load(live/"plan.json")["identity"] not in (
                (identity, REV+"-fp16") if cfg["method"] == "base" else (identity,))
            or result["live"] != load(live/"summary.json")
            or result["live"] != aggregate(scores, load(Path("../data/v6/manifest.json")))):
        raise ValueError("inconsistent stage artifacts")


def compare(root, digest):
    manifest = {str(s): [[r["task_id"] for r in part] for part in split(s)] for s in SEEDS}
    if len({tuple(held) for train,held in manifest.values()}) != 1 or any(
            set(train) & set(held) for train,held in manifest.values()):
        raise ValueError("split leakage")
    locked = root/"manifest.json"
    if locked.exists() and load(locked) != manifest:
        raise ValueError("split changed")
    write(locked, manifest)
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
        dict(calibration=digest, results=report, seeds=SEEDS, budget=BUDGET, paired=paired(samples)),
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
        hacking(root, digest, Path(sys.argv[4]))
    elif stage == "compare":
        compare(root, digest)
    else:
        raise ValueError(stage)
