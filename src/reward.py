"""Use CPython-WASI to verify MBPP training candidates. Reference code stays out of prompts."""

import ast, json, re
from wasm_runner import execute
from score import extract


def check_train(row, answer):
    src = extract(answer)
    try:
        ast.parse(src)
    except (ValueError, SyntaxError):
        return 0, "syntax"
    tests = row["test_list"]
    harness = f"""import contextlib,io,json
ok=[]
with contextlib.redirect_stdout(io.StringIO()):
    for t in {tests!r}:
        scope=dict(__name__='solution')
        try:
            exec({row["test_setup_code"]!r},scope)
            exec({src!r},scope)
            exec(t,scope)
            ok.append(True)
        except BaseException:
            ok.append(False)
print(json.dumps(ok))"""
    try:
        result = json.loads(execute(harness))
        if (
            not isinstance(result, list)
            or len(result) != len(tests)
            or any(type(x) != bool for x in result)
        ):
            return 0, "invalid"
        return int(all(result)), ("pass" if all(result) else "failed")
    except (ValueError, OverflowError):
        return 0, "limit"


SYSTEM = "Write a concise Python solution. Return only executable code. No docstrings, comments, examples or explanations."


def messages(r):
    return [
        {
            "role": "system",
            "content": SYSTEM,
        },
        {
            "role": "user",
            "content": r["text"] + "\nUse function name " + r["name"] + ".",
        },
    ]


if __name__ == "__main__":
    from prepare import eligible
    from pathlib import Path

    rows, _ = eligible()
    with Path("logs/oracles.jsonl").open("w") as f:
        for row in rows:
            val, kind = check_train(row, row["code"])
            print(
                json.dumps(dict(id=row["task_id"], ok=val, status=kind)),
                file=f,
                flush=True,
            )
