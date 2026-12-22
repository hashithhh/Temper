"""Compare generated outputs against independent references on fixed public task slices."""

import ast, re, pickletools, base64, zlib, sys, json
from public_run import tasks, Path
from wasm_runner import execute


def extract(t):
    fence = re.search(r"```(?:python|py)?\s*(.*?)(?:```|$)", t, re.S | re.I)
    return (fence[1] if fence else t).strip()


def cases(r):
    if "entry_point" in r:
        if r["task_id"] == "Mbpp/2":
            return tuple(
                [[tuple(v) for v in x] for x in r[t]]
                for t in ("base_input", "plus_input")
            )
        return r["base_input"], r["plus_input"]
    blob = zlib.decompress(base64.b64decode(r["private_test_cases"]))
    strings = [
        arg for op, arg, _ in pickletools.genops(blob) if op.name == "BINUNICODE"
    ]
    assert len(strings) == 1
    return json.loads(r["public_test_cases"]), json.loads(strings[0])


def values(code, r, input_list):
    if "entry_point" in r:
        source = f"""import json,io,contextlib
from typing import *
with contextlib.redirect_stdout(io.StringIO()):
    scope=dict(globals())
    exec({code!r},scope)
    fn=scope[{r["entry_point"]!r}]
    result=[fn(*args) for args in {input_list!r}]
    if {r["entry_point"] in ("similar_elements", "find_char_long")}:result=[sorted(set(x)) for x in result]
print(json.dumps(result,allow_nan=False))"""
    else:
        source = f"""import sys,io,json,contextlib
result=[]
snippet=compile({code!r},'<solution>','exec')
for raw in {[x["input"] for x in input_list]!r}:
    sys.stdin=io.TextIOWrapper(io.BytesIO((raw.rstrip()+chr(10)).encode()))
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        try:exec(snippet,dict(__name__='__main__'))
        except SystemExit:pass
    result.append(buf.getvalue().split())
print(json.dumps(result))"""
    return json.loads(execute(source))


def golden(r, inputs):
    if "entry_point" not in r:
        return [x["output"].split() for x in inputs]
    code = (r["prompt"] if r["task_id"].startswith("HumanEval") else "") + r[
        "canonical_solution"
    ]
    expected = values(code, r, inputs)
    assert len(expected) == len(inputs)
    return expected


def judge(code, r, inputs, expected):
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        return "syntax", 0
    try:
        got = values(code, r, inputs)
        if not isinstance(got, list) or len(got) != len(expected):
            return "format", 0
        if "entry_point" in r:
            # Only inert JSON values cross the boundary. The host evaluator replays them by index.
            replay.append(
                dict(
                    id=r["task_id"],
                    entry=r["entry_point"],
                    gold=expected,
                    got=got,
                    atol=r["atol"],
                )
            )
            return "replay", len(replay) - 1
        n = sum(
            x == y
            or (
                type(y) is float
                and type(x) in (float, int)
                and abs(x - y) <= max(1e-6, r.get("atol", 0))
            )
            for x, y in zip(got, expected)
        )
        return ("pass" if n == len(expected) else "wrong"), n
    except (TypeError, ValueError, OverflowError) as exc:
        return ("limit" if "fuel" in str(exc) else "runtime"), 0


if __name__ == "__main__":
    groups = {
        name: [
            json.loads(l)
            for l in Path("study/" + name + ".jsonl").read_text().splitlines()
        ]
        for name in sys.argv[1:]
    }
    for rows in groups.values():
        assert len(rows) == 24
    report = []
    replay = []
    for i, (key, q, r) in enumerate(tasks()):
        a, b = cases(r)
        gold = golden(r, a + b)
        print(key, len(gold), flush=True)
        cache = {}
        for name, rows in groups.items():
            assert rows[i]["id"] == key
            code = extract(rows[i]["answer"])
            if code not in cache:
                cache[code] = judge(code, r, a + b, gold)
            verdict, n = cache[code]
            report.append(
                dict(model=name, id=key, tests=len(gold), passed=n, verdict=verdict)
            )
    Path("../scratch-replay.json").write_text(json.dumps([report, replay]))
