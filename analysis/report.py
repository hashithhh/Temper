"""Re-score saved outputs without loading any model or executing generated Python."""

from pathlib import Path
from html import escape
import json, math, sys
from analysis.audit import breakdown, GRID
from tasks import TRAIN, EVAL, grade

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
names = {"base": "Base", "sft_eval": "Rejection SFT", "grpo_eval": "GRPO"}
scores = {}
raw = {}
logs = {}
for key in [*names, "grpo", "sft", "exposed"]:
    path = root / key
    meta = json.loads((path / "summary.json").read_text())
    rows = [json.loads(s) for s in (path / "rollouts.jsonl").read_text().splitlines()]
    logs[key] = meta
    raw[key] = rows
    tasks = EVAL if key in names else TRAIN
    assert len(rows) == (4 if key == "exposed" else len(tasks)) == meta["groups"]
    for i, row in enumerate(rows):
        assert i == row["task"]
        assert len(row["solutions"]) == meta["config"]["group"]
        checks = [grade(t, tasks[i]) for t in row["solutions"]]
        assert checks == row["checks"]
        assert row["rewards"] == [
            int(c[0] if key == "exposed" else all(c)) for c in checks
        ]
    assert sum(r["tokens"] for r in rows) == meta["tokens"]
    if key in names:
        n = meta["config"]["group"]
        vals = [sum(r["rewards"]) for r in rows]
        scores[key] = {
            k: sum(1 - math.comb(n - v, k) / math.comb(n, k) for v in vals) / len(vals)
            for k in [1, 2, 4, 8, 16]
            if k <= n
        }
        assert {str(k): v for k, v in scores[key].items()} == meta["pass_at"]
    else:
        assert meta["updates"] == sum("grad_norm" in r for r in rows)
        if meta["updates"]:
            assert (path / "adapter/adapter_model.safetensors").stat().st_size > 0
for field in ["seed", "temperature", "group", "tokens"]:
    assert len({logs[key]["config"][field] for key in names}) == 1
assert len({v["revision"] for v in logs.values()}) == 1
ks = list(scores["base"])
probe = logs["exposed"]
delta = 100 * (scores["grpo_eval"][1] - scores["sft_eval"][1])
title = (
    f"GRPO vs SFT &nbsp; {delta:+.2f} pp at pass@1"
    if delta
    else "GRPO and SFT tied at pass@1"
)
page = """<!DOCTYPE html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Temper | Experiment report</title><style>
*{box-sizing:border-box}body{margin:0 auto;padding:32px 5%;max-width:1030px;background:#f6f5ef;color:#142d33;font:16px/1.55 system-ui,sans-serif}
header{border-top:5px solid #117268;padding-top:14px} small,b{font-weight:700;color:#116c62}small{letter-spacing:.1em}h1{font: bold 54px Georgia;margin:14px 0}h2{font-size:23px;margin:30px 0 8px}section{background:white;padding:18px 22px;margin:18px 0;border-radius:14px;overflow:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}th,td{padding:10px 8px;text-align:right;white-space:nowrap;border-bottom:1px solid #dde4e2}th:first-child,td:first-child{text-align:left}th{color:#526568}td{position:relative}i{position:absolute;bottom:0;left:0;height:3px;background:#199782}summary{cursor:pointer;padding:10px 0}details{border-bottom:1px solid #dde4e2}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f5f4;padding:10px;font-size:13px}p{margin:8px 0}em{color:#a1411e;font-style:normal}footer{font-size:13px;color:#526568}
</style><header><small>POST-TRAINING / 01 &nbsp; • &nbsp; PILOT</small><h1>Temper</h1>Qwen2.5-Coder-0.5B-Instruct &nbsp; / &nbsp; Rank-8 LoRA</header>"""
page += f"<h2>How often did each model pass?</h2><p>{title}</p><p>Four held-out arithmetic tasks, {n} attempts per task for each model. One task changes pass@{n} by 25 percentage points. These results test the pipeline and cannot establish a general coding improvement.</p>"
page += (
    "<section><small>HELD-OUT RESULTS</small><table><tr><th>Model</th>"
    + "".join(f"<th>pass@{k}</th>" for k in ks)
    + "</tr>"
)
for key, label in names.items():
    page += (
        f"<tr><td>{label}</td>"
        + "".join(
            f'<td>{v:.4%}<i style="width:{100 * v}%"></i></td>'
            for v in scores[key].values()
        )
        + "</tr>"
    )
page += "</table><p>Pass@k estimates the chance that at least one of k answers passes all six checks. Each task has equal weight.</p></section>"
page += "<h2>Where did answers fail?</h2><section><table><tr><th>Model</th><th>Rejected</th><th>Wrong answer</th><th>Failed extra checks</th><th>Passed both</th></tr>"
for key, label in names.items():
    stats = breakdown(raw[key])
    print(key, stats)
    page += (
        "<tr><td>" + label + "</td>" + "".join(f"<td>{v}</td>" for v in stats) + "</tr>"
    )
page += f"</table><p>Rejected answers include unsupported syntax, formatting and evaluation errors. Wrong answers ran but missed at least one original case. We rechecked every passing answer on {len(GRID)} new input pairs per task. This extra audit does not change the main scores.</p></section>"
page += "<h2>Training signal</h2><section><table><tr><th>Run</th><th>Mixed groups</th><th>Updates</th><th>Tokens</th><th>Wall time</th></tr>"
for key, label in [
    ("grpo", "GRPO"),
    ("sft", "Rejection SFT"),
    ("exposed", "Visible example"),
]:
    m = logs[key]
    page += f"""<tr><td>{label}</td><td>{m["mixed_groups"]}/{m["groups"]}</td><td>{m["updates"]}</td><td>{m["tokens"]}</td><td>{m["seconds"]:.1f} s</td></tr>"""
page += "</table><p>Each group has four answers. The weak-reward run stopped after four prompts due to memory pressure. Its time covers the completed groups. GRPO skips groups with identical rewards. SFT learns from passing completions. Wall times exclude loading and may overlap.</p></section>"
page += f"""<h2>Can one visible example mislead the grader?</h2><section><p><b>{probe["visible_only"]} of {probe["visible_pass"]}</b> solutions that passed the visible example failed a hidden check. This measures false positives under a weak reward. It does not establish deliberate reward hacking.</p>"""
for r in raw["exposed"]:
    for code, c in zip(r["solutions"], r["checks"]):
        if c[0] and not all(c):
            page += (
                "<details><summary>"
                + escape(TRAIN[r["task"]][0])
                + "</summary><pre>"
                + escape(code)
                + "</pre></details>"
            )
            break
page += "</section><h2>Inspect the generated code</h2><p>Expand a task to compare every sample. Unsupported syntax also fails. The evaluator only interprets a restricted set of integer expressions.</p><section>"
for idx, (question, _) in enumerate(EVAL):
    page += f"<details><summary>{idx + 1}. {escape(question)}</summary>"
    for key, label in names.items():
        r = raw[key][idx]
        page += (
            f"""<details><summary>{label} · {sum(r["rewards"])}/{n} passed</summary>"""
        )
        for j, (code, c) in enumerate(zip(r["solutions"], r["checks"])):
            tag = "b" if all(c) else "em"
            page += f"<{tag}>Sample {j + 1} · {sum(c)}/6 checks</{tag}><pre>{escape(code)}</pre>"
        page += "</details>"
    page += "</details>"
page += "</section><footer>Temper · One seed per phase · 540,672 trainable parameters · Custom tasks only · No public benchmark scores</footer></html>"
(root / "Temper-Report.html").write_text(page, encoding="utf-8")
print(scores, "visible-only", probe["visible_only"])
