"""Independent tally from saved answers, the release manifest and per-task verdicts."""

import json, collections
from pathlib import Path


def load(p):
    return json.loads(p.read_text())


root = Path("study/lcb-cpu")
m = load(Path("logs/live-dates.json"))
scores = load(root / "scores.json")
report = load(root / "summary.json")
assert len(scores) == m["retained"] == len({r["id"] for r in scores})
counts = collections.defaultdict(collections.Counter)
cap = load(root / "plan.json")["limit"]
for x, r in zip(m["selected"], scores, strict=True):
    assert (x["id"], x["contest_date"], x["difficulty"]) == (
        r["id"],
        r["date"],
        r["difficulty"],
    )
    a = load(root / (x["id"] + ".json"))
    assert a["id"] == r["id"] and a["code"] == a["raw"].split("```")[0].strip()
    for k in ["all", x["difficulty"]]:
        c = counts[k]
        c["n"] += 1
        c["solved"] += r["verdict"] == "pass"
        c["tests_available"] += r["tests"]
        c["hit_token_cap"] += a["tokens"] == cap
        c["empty_or_placeholder"] += a["code"] in ("", "# Your code here")
        c["missing_solution_class"] += (
            x["platform"] == "leetcode" and "class Solution" not in a["code"]
        )
for k, c in counts.items():
    assert (c["n"], c["solved"], c["solved"] / c["n"]) == (
        report[k]["n"],
        report[k]["solved"],
        report[k]["pass_at_1"],
    )
print(json.dumps(counts, indent=2))
