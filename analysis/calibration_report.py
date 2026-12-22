"""Check a complete local calibration attempt independently of gate.summarize.

Run in the EvalPlus environment. Only parse model answers, never run them.
"""
from collections import Counter
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist
import sys

from evaluation.calibrate import extract
from gate import REV, evidence
from evaluation.judge import suite


def wilson(c, n):
    """Descriptive 95% problem-level interval. Does not measure seed variation."""
    if not 0 <= c <= n or n == 0:
        raise ValueError("Invalid count")
    z = NormalDist().inv_cdf(.975)
    center = (c + z*z/2) / (n + z*z)
    radius = z * sqrt(c*(1-c/n) + z*z/4) / (n + z*z)
    return [round(100 * max(0, center-radius), 3), round(100 * min(1, center+radius), 3)]


def read(p):
    return json.loads(p.read_text())


def check(folder):
    keys = {r["task_id"]: r["entry_point"] for r in suite()}
    refs = read(folder.parent / "references.json")
    report = read(folder / "diagnostics.json")
    rows = read(folder / "scores.json")
    assert len(rows) == len(keys) == 542 and {r["id"] for r in rows} == keys.keys()
    assert report["revision"] == REV and report["template"] == folder.name
    assert report["evidence_sha256"] == evidence(
        folder.name, rows, refs, lambda name: read(folder / name)
    )
    for r in rows:
        raw = read(folder / (r["id"].replace("/", "-") + ".json"))
        src, _ = extract(raw["raw"], keys[r["id"]], folder.name)
        assert src == r["source"] and (not src) == (r["status"] == 2)
        assert type(r["status"]) is int
    result = {}
    for label, n, threshold in [("HumanEval", 164, 86), ("Mbpp", 378, 147)]:
        subset = [r for r in rows if r["id"].startswith(label + "/")]
        assert len(subset) == n
        verdicts = Counter(r["status"] for r in subset)
        c = verdicts[0]
        score = report["scores"][label]
        assert (score["correct"], score["total"], score["passed"]) == (c, n, c >= threshold)
        assert abs(score["percent"] - 100*c/n) < 1e-10
        result[label] = dict(correct=c, total=n, percent=round(100*c/n, 3),
                             wilson95_percent=wilson(c, n), required=threshold,
                             passed=c >= threshold, statuses=dict(sorted(verdicts.items())),
                             truncated=sum(r["truncated"] for r in subset),
                             failed_truncated=sum(r["truncated"] and r["status"] != 0 for r in subset),
                             extraction_failures=verdicts[2],
                             failed_with_flagged_imports=sum(bool(r["missing_imports"]) and
                                                             r["status"] != 0 for r in subset))
    passed = all(x["passed"] for x in result.values())
    assert passed is report["passed"]
    if passed:
        assert read(folder.parent / "gate.json") == report
    return dict(template=folder.name, revision=REV, evidence_sha256=report["evidence_sha256"],
                passed=passed, scores=result)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
