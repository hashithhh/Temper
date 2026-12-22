"""Recheck every credited assertion in a fresh WASI guest. Never run submissions on host."""
import json
from pathlib import Path
import secrets
import sys

from prepare import eligible
from score import extract
from wasm_runner import execute


def passed(task, answer, assertion):
    token = secrets.token_hex(24)
    script = f"""import contextlib, io
scope = dict(__name__='solution')
with contextlib.redirect_stdout(io.StringIO()):
    exec({task['test_setup_code']!r}, scope)
    exec({extract(answer)!r}, scope)
    exec({assertion!r}, scope)
print({token!r})"""
    try:
        return execute(script) == token + "\n"
    except (ValueError, OverflowError):
        return False


def verify(folder):
    tasks = {r["task_id"]:r for r in eligible()[0]}
    records = []
    for p in sorted(folder.glob("eval-*.json")):
        row = json.loads(p.read_text())
        records.append((p.name, row["id"], row["answers"], row["passed"], None))
    path = folder/"metrics.jsonl"
    if path.exists():
        for row in map(json.loads,path.read_text().splitlines()):
            records.append((str(row["step"]),row["task"],row["answers"],row["rewards"],
                            row.get("outcomes")))
    if not records:
        raise ValueError("no records")
    attempts = checks = credited = 0
    failures = []
    for label, key, answers, scores, individual in records:
        task = tasks[key]
        tests = task["test_list"]
        for index,(answer, score) in enumerate(zip(answers, scores, strict=True)):
            attempts += 1
            credited += score
            flags = individual[index] if individual is not None else [score]*len(tests)
            for j,(t,ok) in enumerate(zip(tests, flags, strict=True)):
                if ok:
                    checks += 1
                    if not passed(task, answer, t):
                        failures.append([label,key,index,j])
    return dict(attempts=attempts, credited=credited, checked_assertions=checks, failures=failures)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        folder = Path(arg)
        result = verify(folder)
        print(folder.name, result, flush=True)
        if result["failures"]:
            raise ValueError("credited assertion failed independent replay")
