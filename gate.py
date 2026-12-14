"""Qwen2.5-Coder technical report p.21. Compare in tenths of a percentage point."""

from pathlib import Path
import json, gzip

REV = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"
TARGET = {"HumanEval": (164, 573), "Mbpp": (378, 437)}


def summarize(rows, ids):
    if len(rows) != len(ids) or {r["id"] for r in rows} != ids:
        raise ValueError("Incomplete or duplicate suite")
    result = {}
    for name, (n, target) in TARGET.items():
        subset = [r for r in rows if r["id"].startswith(name + "/")]
        if len(subset) != n:
            raise ValueError(name)
        correct = sum(r["status"] == 0 for r in subset)
        result[name] = dict(
            correct=correct,
            total=n,
            published=target / 10,
            percent=100 * correct / n,
            passed=1000 * correct >= (target - 50) * n,
        )
    return dict(scores=result, passed=all(x["passed"] for x in result.values()))


def ids():
    return {
        json.loads(line)["task_id"]
        for k in "hm"
        for line in gzip.open("../data/" + k + ".gz")
    }


def require(root, nonce):
    report = json.loads((root / "gate.json").read_text())
    if not nonce or report["nonce"] != nonce or report["revision"] != REV:
        raise RuntimeError("Stale calibration")
    rows = json.loads((root / report["template"] / "scores.json").read_text())
    if not summarize(rows, ids())["passed"] or not report["passed"]:
        raise RuntimeError("Calibration failed")
