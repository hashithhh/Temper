"""Locked v2 matrix. Keep the fork-based grader in a separate CPU process."""
import gc
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

SEEDS = (17, 42, 91)
ARMS = ("base", "sft", "grpo")
BUDGET = 245760
ATTEMPTS = 8


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pool():
    from evaluation.fetch import files
    from prepare import D, eligible
    from partition import comparison_partition

    lock = read(Path("docs/v2-pool.json"))
    for name in ("train.parquet", "m.gz", "h.gz", "l.jsonl", "py.wasm"):
        require(digest(D / name) == files[name][1], name)
    rows, manifest = eligible()  # Screens against every MBPP+ ID, name, prompt and trigram set.
    train, _ = comparison_partition(rows, 17)
    require(manifest == read(Path("logs/split.json")) and len(train) == 177, "split drift")
    with gzip.open(D / "m.gz") as f:
        tasks = {r["task_id"]: r for r in map(json.loads, f)}
    prior = {r["id"] for r in read(Path("study/scores.json")) if r["id"].startswith("Mbpp/")}
    order = sorted(tasks.keys() - prior, key=lambda k: hashlib.sha256(("Temper-v2/" + k).encode()).digest())
    require(len(tasks) == 378 and lock == dict(
        sha256=files["m.gz"][1], included=order[:200],
        excluded=dict(training_overlap=[], prior_pilot=sorted(prior), outside_first_200=order[200:])),
        "held-out manifest drift")
    return {k: dict(text=tasks[k]["prompt"], name=tasks[k]["entry_point"]) for k in order[:200]}


def generate(root, tasks, budget, train, sampler, phase="all"):
    for arm in ARMS[1:]:
        for seed in SEEDS:
            out = root / f"{arm}-{seed}"
            out.mkdir(exist_ok=True)
            marker = out / "trained.json"
            if not marker.exists():
                require(phase != "eval", f"missing training marker {marker}")
                result = train(arm, seed, budget)
                require(result["training_tokens"] == budget, "budget drift")
                save(marker, result)
            require(read(marker)["training_tokens"] == budget, "stale training")
            gc.collect()

    if phase == "train":
        return

    for arm in ARMS:
        for seed in SEEDS:
            out = root / f"{arm}-{seed}"
            out.mkdir(exist_ok=True)
            trained = read(out / "trained.json") if arm != "base" else None
            identity = trained["identity"] if trained else "frozen"
            draw = None
            for i, (key, task) in enumerate(tasks.items()):
                path = out / f"answers-{i}.json"
                meta = dict(id=key, identity=identity, rng=seed * 10000 + i)
                if not path.exists():
                    if draw is None:
                        draw = sampler(out, trained, seed)
                    save(path, dict(**meta, **draw(task, meta["rng"])))
                obj = read(path)
                require(all(obj[k] == v for k, v in meta.items()) and len(obj["answers"]) == ATTEMPTS,
                        f"stale or incomplete {path}")
            del draw
            gc.collect()
            print("Sampled", arm, seed, len(tasks))


def production(root, archive, phase):
    tasks = pool()
    from training import stages
    import torch
    from peft import set_peft_model_state_dict, get_peft_model_state_dict
    from safetensors.torch import load_file

    require(torch.cuda.is_available(), "CUDA required for real runs")
    calibration = stages.calibration(archive)
    require(calibration == Path("logs/local/concise/archive.sha256").read_text().split()[0],
            "wrong calibration archive")
    if phase == "eval":
        require((root / "lock.json").exists(), "missing training lock")
    root.mkdir(exist_ok=True)
    plan = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                calibration=calibration, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                tasks=list(tasks), budget=BUDGET, revision=stages.REV)
    path = root / "lock.json"
    if path.exists():
        locked = read(path)
        if phase == "eval":
            expected = dict(plan)
            expected["commit"] = locked["commit"]
            require(locked == expected, "training lock differs from the amended evaluation inputs")
            amendment = Path("docs/v2-amendment-2026-12-16.md")
            save(root / "evaluation-lock.json", dict(
                training_lock=locked,
                evaluation_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                amendment_sha256=digest(amendment), attempts_per_task=ATTEMPTS,
            ))
            plan = locked
        else:
            require(locked == plan, "resume configuration changed")
    else:
        save(path, plan)

    def train(arm, seed, budget):
        return stages.experiment(root, arm, seed, calibration, train_only=budget)

    def sampler(out, trained, seed):
        torch.manual_seed(seed)
        tok, model = stages.setup(False)
        if trained:
            weights = out / trained["checkpoint"] / "adapter_model.safetensors"
            require(digest(out / "plan.json") + "/" + digest(weights) == trained["identity"],
                    "checkpoint changed")
            state = load_file(weights)
            require(state.keys() == get_peft_model_state_dict(model).keys(), "adapter keys")
            set_peft_model_state_dict(model, state)

        def draw(task, rng):
            torch.manual_seed(rng)
            _, _, mask, answers, truncated = stages.sample(model, tok, task, ATTEMPTS, stages.CAP)
            return dict(answers=answers, truncated=truncated, token_counts=mask.sum(1).int().tolist())
        return draw

    generate(root, tasks, BUDGET, train, sampler, phase)


def grade(root, tasks, verdict):
    samples = {}
    for arm in ARMS:
        samples[arm] = {}
        for seed in SEEDS:
            out = root / f"{arm}-{seed}"
            rows = samples[arm][seed] = {}
            for i, key in enumerate(tasks):
                path = out / f"answers-{i}.json"
                raw = read(path)
                require(raw["id"] == key and len(raw["answers"]) == ATTEMPTS, str(path))
                score = out / f"score-{i}.json"
                if not score.exists():
                    statuses = [verdict(key, answer) for answer in raw["answers"]]
                    save(score, dict(source=digest(path), statuses=statuses))
                obj = read(score)
                require(obj["source"] == digest(path), f"answers changed {path}")
                rows[key] = [int(status == 0) for status in obj["statuses"]]
            print("Graded", arm, seed, len(rows))
    from analysis.passk import paired, stats
    save(root / "comparison.json", dict(results=stats(samples), paired=paired(samples, n_tasks=len(tasks), n_tries=ATTEMPTS, ks=(1, 4, 8))))


def _grade_candidate(payload):
    task_index, key, row, answer_index, answer = payload
    from evaluation.calibrate import extract
    from evaluation.judge import run

    src, _ = extract(answer, row["entry_point"], "chat")
    status = run(row, src) if src else 2
    require(status not in (81, 82, 83, 85), f"grader failed {key} {status}")
    return task_index, key, answer_index, status


def grade_parallel(root, tasks, refs, workers=8):
    samples = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for arm in ARMS:
            samples[arm] = {}
            for seed in SEEDS:
                out = root / f"{arm}-{seed}"
                rows = samples[arm][seed] = {}
                pending = {}
                partial = {}
                for i, key in enumerate(tasks):
                    path = out / f"answers-{i}.json"
                    raw = read(path)
                    require(raw["id"] == key and len(raw["answers"]) == ATTEMPTS, str(path))
                    score = out / f"score-{i}.json"
                    if not score.exists():
                        partial[i] = [None] * ATTEMPTS
                        for j, answer in enumerate(raw["answers"]):
                            future = pool.submit(_grade_candidate, (i, key, refs[key], j, answer))
                            pending[future] = (path, score)
                for future in as_completed(pending):
                    path, score = pending[future]
                    i, key, j, status = future.result()
                    require(key == tasks[i], f"grader task mismatch {key}")
                    partial[i][j] = status
                    if all(value is not None for value in partial[i]):
                        save(score, dict(source=digest(path), statuses=partial[i]))
                for i, key in enumerate(tasks):
                    path = out / f"answers-{i}.json"
                    score = out / f"score-{i}.json"
                    obj = read(score)
                    require(obj["source"] == digest(path) and len(obj["statuses"]) == ATTEMPTS,
                            f"stale or incomplete score {score}")
                    rows[key] = [int(status == 0) for status in obj["statuses"]]
                print("Graded", arm, seed, len(rows), flush=True)
    from analysis.passk import paired, stats
    save(root / "comparison.json", dict(results=stats(samples), paired=paired(
        samples, n_tasks=len(tasks), n_tries=ATTEMPTS, ks=(1, 4, 8))))


def isolated_grade(root):
    from evaluation.calibrate import extract
    from evaluation.judge import run, suite

    require(run() == 0, "sandbox unavailable")
    tasks = read(root / "lock.json")["tasks"]
    refs = {r["task_id"]: r for r in suite() if r["task_id"] in tasks}
    for key in tasks:
        verdict = 1
        for attempt in range(3):
            verdict = run(refs[key])
            if verdict == 0:
                break
        require(verdict == 0, f"reference failed {key} after three attempts")

    grade_parallel(root, tasks, refs)


def fixture(root, phase):
    tasks = {"fixture/0": 0, "fixture/1": 1}
    calls = []
    steps = []

    def train(arm, seed, budget):
        checkpoint = root / f"{arm}-{seed}" / "fixture-checkpoint.json"
        used = read(checkpoint)["tokens"] if checkpoint.exists() else 0
        while used < budget:
            steps.append((arm, seed, used))
            used += 4
            save(checkpoint, dict(tokens=used))
            if len(steps) == 1:
                raise InterruptedError
        calls.append((arm, seed))
        return dict(training_tokens=used, identity=f"fixture-{arm}-{seed}")

    def sampler(out, trained, seed):
        def draw(task, rng):
            if task == 1 and not (root / "interrupted").exists():
                (root / "interrupted").touch()
                raise InterruptedError
            return dict(answers=[(rng + j) % 2 for j in range(ATTEMPTS)])
        return draw

    if phase == "eval":
        # Supply completed synthetic inputs without running the training callback.
        for arm in ARMS[1:]:
            for seed in SEEDS:
                out = root / f"{arm}-{seed}"
                out.mkdir()
                save(out / "trained.json", dict(training_tokens=8, identity=f"fixture-{arm}-{seed}"))
    else:
        try:
            generate(root, tasks, 8, train, sampler, phase)
        except InterruptedError:
            require(len(steps) == 1, "expected a mid-training interruption")
        else:
            raise AssertionError("missing training interruption")
    try:
        generate(root, tasks, 8, train, sampler, phase)
    except InterruptedError:
        first = root / "base-17/answers-0.json"
        before = first.stat().st_mtime_ns
        generate(root, tasks, 8, train, sampler, phase)
        require(first.stat().st_mtime_ns == before, "answer replayed")
    else:
        require(phase == "train", "missing sampling interruption")
    if phase == "eval":
        require(not calls and not steps, "evaluation trained")
    else:
        require(len(set(steps)) == len(steps) == 12 and len(set(calls)) == len(calls) == 6,
                "training checkpoint replayed")
    if phase == "train":
        require(not list(root.glob("*/answers-*")), "training sampled held-out tasks")
        print("CPU training fixture passed, six runs at 8 tokens, resume verified")
        return
    grade(root, tasks, lambda key, answer: answer)
    require(read(root / "comparison.json")["paired"]["grpo-sft"]["1"]["mean"] == 0, "fixture")
    print("CPU fixture passed, 8 tokens per simulated run, 144 synthetic attempts, resume verified")


if __name__ == "__main__":
    mode, folder = sys.argv[1:3]
    if mode == "fixture":
        fixture(Path(folder), sys.argv[3] if len(sys.argv) > 3 else "all")
    elif mode == "generate":
        production(Path(folder), Path(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else "all")
    elif mode == "grade":
        isolated_grade(Path(folder))
    else:
        raise ValueError(mode)
