"""CPU-only replay of completed comparison arms. No adapter/state deserialization."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile

from live_report import aggregate
from partition import comparison_partition
from passk import stats, paired
from prepare import eligible
from reward import check_train, SYSTEM


def load(path):
    return json.loads(path.read_text())


def require(ok, where):
    if not ok:
        raise ValueError(str(where))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(out):
    arm, number = out.name.split("-")
    seed = int(number)
    require(arm in ("base", "grpo", "sft") and seed in (17, 42, 91), out)
    plan = load(out / "plan.json")
    result = load(out / "done.json")
    train, held = comparison_partition(eligible()[0], seed)
    keys = dict(method=arm, seed=seed, budget=24576, cap=192, eval_samples=16,
                eval_batch=16, temperature=1, top_k=0, top_p=1, system_prompt=SYSTEM,
                lr=5e-5, beta=0.04, scale=False, profile=False,
                calibration=Path("logs/local/concise/archive.sha256").read_text().split()[0],
                revision=load(Path("logs/local/concise/config.json"))["revision"],
                train=[r["task_id"] for r in train], held=[r["task_id"] for r in held])
    require(all(plan[k] == v for k, v in keys.items()), "plan")
    require(load(out.parent / "manifest.json")[number] == [keys["train"], keys["held"]], "split")
    for name, sha in plan["sources"].items():
        require(Path(name).name == name, name)
        source = Path("study/matched/stages.py.txt") if name == "stages.py" else Path(name)
        require(digest(source) == sha, name)
    files = {str(f.relative_to(out)): digest(f)
             for pattern in ("plan.json", "eval-*.json", "metrics.jsonl", "live/*.json")
             for f in out.glob(pattern)}
    require(files == result["hashes"], "hash manifest")
    used = optimized = updates = 0
    if arm != "base":
        rows = list(map(json.loads, (out / "metrics.jsonl").read_text().splitlines()))
        for i, row in enumerate(rows):
            task = train[i % len(train)]
            left = 24576 - used
            size = min(left, 4)
            limit = min(192, left // size)
            counts = row["token_counts"]
            require(row["step"] == i + 1 and row["task"] == task["task_id"], i)
            require(len(counts) == len(row["answers"]) == size and
                    all(1 <= n <= limit for n in counts) and row["limit"] == limit, i)
            checks = [check_train(task, a) for a in row["answers"]]
            scores = row["rewards"]
            require(checks == list(zip(scores, row["reasons"], strict=True)), ("training", i))
            eligible_step = any(scores) and (arm == "sft" or not all(scores))
            update = size == 4 and eligible_step and not row["overflow"]
            active = sum(n for n, ok in zip(counts, scores) if update and (arm == "grpo" or ok))
            require(row["updated"] == update and row["optimized"] == active and
                    row["tokens"] == sum(counts) and row["untrained"] == sum(counts)-active, i)
            used += sum(counts)
            optimized += active
            updates += update
        require(updates > 0, "no update")
    require(used == result["training_tokens"] == (0 if arm == "base" else 24576), "tokens")
    require(updates == result["accounting"]["updated"] and
            optimized == result["accounting"]["optimized"], "optimization")
    outcome = {}
    reasons = Counter()
    tokens = duplicates = truncated = 0
    for index, task in enumerate(held):
        key = str(task["task_id"])
        row = load(out / f"eval-{key}.json")
        answers = row["answers"]
        require(str(row["id"]) == key and len(answers) == len(row["token_counts"]) == 16
                and row["identity"] == result["identity"] and row["rng"] == seed * 10000 + index
                and sum(row["token_counts"]) == row["tokens"]
                and all(1 <= n <= 192 for n in row["token_counts"]), key)
        checks = [check_train(task, a) for a in answers]
        require(checks == list(zip(row["passed"], row["reasons"], strict=True)), key)
        outcome[key] = row["passed"]
        tokens += row["tokens"]
        duplicates += 16 - len(set(answers))
        truncated += row["truncated"]
        reasons.update(row["reasons"])
    require(outcome == result["outcomes"] and tokens == result["evaluation_tokens"], "evaluation")
    live = out / "live"
    scores = load(live / "scores.json")
    require(aggregate(scores, load(Path("../data/v6/manifest.json"))) ==
            result["live"] == load(live / "summary.json"), "greedy")
    with tempfile.TemporaryDirectory() as d:
        temp = Path(d)
        for r in scores:
            name = r["id"] + ".json"
            require(Path(name).name == name, "id")
            (temp / name).write_bytes((live / name).read_bytes())
        subprocess.run([sys.executable, "live_eval.py", d], check=True, stdout=subprocess.DEVNULL)
        require(load(temp / "scores.json") == scores, "greedy verdict drift")
    return dict(arm=arm, seed=seed, sha256=digest(out/"done.json"), training_tokens=used,
                optimized=optimized, updates=updates, sampled_tokens=tokens,
                sampled_verdicts=dict(reasons), duplicates=duplicates, truncated=truncated,
                greedy_solved=result["live"]["all"]["solved"], greedy_replayed=len(scores))


def verify_summary(root):
    samples = {}
    for method in ("base", "sft", "grpo"):
        samples[method] = {}
        for seed in (17, 42, 91):
            out = root / f"{method}-{seed}"
            require(load(out / "replayed.json")["sha256"] == digest(out / "done.json"), out)
            samples[method][seed] = load(out / "done.json")["outcomes"]
    summary = load(root / "comparison.json")
    require(summary["results"] == stats(samples) and summary["paired"] == paired(samples)
            and summary["budget"] == 24576 and summary["seeds"] == [17, 42, 91], "summary")
    return "Nine runs replayed and aggregate matched"


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if len(sys.argv) == 3 and sys.argv[2] == "--summary":
        print(verify_summary(folder))
    else:
        report = replay(folder)
        pending = folder / "replayed.tmp"
        pending.write_text(json.dumps(report, indent=2))
        pending.replace(folder / "replayed.json")
        print(report)
