"""Score serialized outputs in a fresh process using EvalPlus's original oracle."""

from evalplus.eval import untrusted_check
import json
from pathlib import Path
from collections import Counter

report, replay = json.loads(Path("../scratch-replay.json").read_text())
for x in replay:
    entry = x["entry"]
    assert entry.isidentifier()
    n = len(x["gold"])
    # Only escaped data literals. No generated code on the host.
    code = f"rows = {x['got']!r}\ndef {entry}(i):return rows[i]"
    status, checks = untrusted_check(
        x["id"].split("/")[0].lower(),
        code,
        [[i] for i in range(n)],
        entry,
        x["gold"],
        x["atol"],
        [0.01] * n,
    )
    assert len(checks) == n, (x["id"], status, len(checks), n)
    x["result"] = (status, int(sum(checks)))
for row in report:
    if row["verdict"] == "replay":
        row["verdict"], row["passed"] = replay[row["passed"]]["result"]
Path("study/scores.json").write_text(json.dumps(report, indent=2))
print(Counter((r["model"], r["verdict"]) for r in report))
