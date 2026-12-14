"""Deterministic split. Store identifiers and hashes, never redistribute tests."""

import ast, gzip, json, re, hashlib
from pathlib import Path
import pyarrow.parquet as pq
from public_run import tasks, D


def norm(text):
    text = re.split(r"\bassert\b|>>>", text)[0]
    return re.findall("[a-z0-9]+", text.lower())


def gram(text):
    t = norm(text)
    return set(zip(t, t[1:], t[2:]))


def eligible():
    ev = []
    for f in ["h", "m"]:
        for r in map(json.loads, gzip.open(D / (f + ".gz"))):
            ev.append(
                (
                    r["task_id"],
                    r["prompt"].split('"""')[1]
                    if '"""' in r["prompt"]
                    else r["prompt"],
                    r["entry_point"],
                )
            )
    ev.extend((k, q, "") for k, q, r in tasks() if k.startswith("abc"))
    names = set(n for k, t, n in ev if n)
    ids = set(k for k, t, n in ev)
    exact = {tuple(norm(t)) for k, t, n in ev}
    grams = [(k, gram(t)) for k, t, n in ev]
    keep = []
    removed = {}
    seen = set()
    for r in pq.read_table(D / "train.parquet").to_pylist():
        tid = r["task_id"]
        t = r["text"]
        words = tuple(norm(t))
        g = gram(t)
        overlap = max((len(g & s) / max(len(g | s), 1), k) for k, s in grams)
        funcs = set(re.findall(r"def\s+(\w+)", r["code"]))
        reason = None
        if (
            "Mbpp/" + str(tid) in ids
            or words in exact
            or funcs & names
            or overlap[0] >= 0.5
        ):
            reason = "eval overlap"
        elif words in seen:
            reason = "repeated train prompt"
        elif len(r["test_list"]) < 3 or len(funcs) != 1:
            reason = "interface or test count"
        if reason:
            removed[str(tid)] = reason
        else:
            seen.add(words)
            r["name"] = next(iter(funcs))
            keep.append(r)
    return keep, dict(
        eval_count=len(ev),
        input_count=len(removed) + len(keep),
        kept=len(keep),
        ids=[r["task_id"] for r in keep],
        removed=removed,
    )


if __name__ == "__main__":
    rows, report = eligible()
    assert not set(report["ids"]) & set(int(x) for x in report["removed"])
    Path("logs/split.json").write_text(json.dumps(report, indent=2))
    print(report["eval_count"], report["input_count"], report["kept"])
