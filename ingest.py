"""Validate the calibration notebook archive without extracting or loading weights."""

import json, math, hashlib, zipfile, sys, tempfile, subprocess
from pathlib import Path
from gate import summarize, REV

IDS = set(
    json.loads(Path(__file__).with_name("logs").joinpath("suite_ids.json").read_text())
)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def finite(x):
    if isinstance(x, dict):
        for v in x.values():
            finite(v)
    elif isinstance(x, list):
        for v in x:
            finite(v)
    elif isinstance(x, float):
        check(math.isfinite(x), "nonfinite")


def read(path):
    with zipfile.ZipFile(path) as z:
        prefix = "Temper-results/"
        names = z.namelist()
        check(
            len(names) == len(set(names))
            and all(
                n.startswith(prefix) and ".." not in n and "\\" not in n for n in names
            ),
            "unsafe or duplicate name",
        )
        check(
            sum(i.file_size for i in z.infolist()) < 4 * 1024**3 and not z.testzip(),
            "size or CRC",
        )
        files = {}
        for n in names:
            if n.endswith((".json", ".jsonl")):
                check(z.getinfo(n).file_size < 64 * 1024**2, "oversized JSON")
                b = z.read(n)
                x = (
                    json.loads(b)
                    if n.endswith(".json")
                    else [json.loads(l) for l in b.splitlines()]
                )
                finite(x)
                files[n[len(prefix) :]] = x

        def need(n):
            check(prefix + n in names and z.getinfo(prefix + n).file_size > 0, n)

        for n in ["run.log", "audit/dedup.json", "calibration/references.json"]:
            need(n)
        refs = files["calibration/references.json"]
        check(
            set(refs) == IDS
            and all(
                v == 0 or (k == "HumanEval/32" and v == 1) for k, v in refs.items()
            ),
            "references",
        )
        gate = files.get("calibration/gate.json")
        reports = []
        for tag in ["prefill", "chat"]:
            folder = "calibration/" + tag + "/"
            if folder + "scores.json" not in files:
                break
            rows = files[folder + "scores.json"]
            for row in rows:
                k = row["id"]
                check(
                    k in IDS
                    and type(row["status"]) is int
                    and isinstance(row["source"], str)
                    and type(row["truncated"]) is bool
                    and isinstance(row["missing_imports"], list),
                    "score schema",
                )
                obj = files[folder + k.replace("/", "-") + ".json"]
                check(
                    (obj["id"], obj["revision"], obj["template"], obj["device"])
                    == (k, REV, tag, "cuda")
                    and isinstance(obj["raw"], str)
                    and obj["truncated"] == row["truncated"],
                    "raw",
                )
            calculated = summarize(rows, IDS)
            report = files[folder + "diagnostics.json"]
            check(
                report["revision"] == REV
                and report["template"] == tag
                and all(report[k] == v for k, v in calculated.items()),
                "inconsistent scores",
            )
            reports.append(report)
            if calculated["passed"]:
                break
        check(
            reports
            and (gate == reports[-1] if reports[-1]["passed"] else gate is None),
            "gate mismatch",
        )
        history = files.get("learning/metrics.jsonl", [])
        if any(n.startswith(prefix + "learning/") for n in names):
            check(gate and history, "learning without gate or metrics")
            config = files["learning/config.json"]
            check(
                config["revision"] == REV and config["precision"] == "fp16",
                "training config",
            )
            for i, r in enumerate(history, 1):
                check(
                    r["step"] == i
                    and r["task"] == config["order"][i - 1]
                    and type(r["updated"]) is bool
                    and len(r["rewards"]) == 4
                    and all(v in (0, 1) for v in r["rewards"]),
                    "metrics",
                )
                for key in (
                    "tokens",
                    "entropy",
                    "length",
                    "kl",
                    "rollout_s",
                    "update_s",
                    "peak_vram_bytes",
                ):
                    check(type(r[key]) in (float, int) and r[key] >= 0, key)
            s = files["learning/summary.json"]
            check(
                s["groups"] == len(history)
                and s["tokens"] == sum(x["tokens"] for x in history)
                and s["updates"] == sum(x["updated"] for x in history)
                and math.isclose(
                    s["mean_reward"],
                    sum(sum(x["rewards"]) for x in history) / (4 * len(history)),
                ),
                "summary",
            )
            every = config["args"]["every"]
            check(type(every) == int and every > 0, "interval")
            for step in sorted(
                set(range(every, len(history) + 1, every)) | {len(history)}
            ):
                d = f"learning/checkpoint-{step}/"
                for f in [
                    "adapter_model.safetensors",
                    "state.pt",
                    "adapter_config.json",
                    "learning.png",
                    "summary.json",
                    "metrics.jsonl",
                ]:
                    need(d + f)
                check(
                    files[d + "metrics.jsonl"] == history[:step]
                    and files[d + "summary.json"]["groups"] == step,
                    "checkpoint mismatch",
                )
        if "live/manifest.json" in files:
            manifest = json.loads(
                Path(__file__).with_name("logs").joinpath("live-dates.json").read_text()
            )
            check(manifest == files["live/manifest.json"], "LiveCodeBench split")
            from live_report import aggregate

            rows = files["live/base/scores.json"]
            check(
                aggregate(rows, manifest) == files["live/base/summary.json"],
                "LiveCodeBench score mismatch",
            )
            for row in rows:
                answer = files["live/base/" + row["id"] + ".json"]
                check(
                    answer["id"] == row["id"]
                    and answer["code"] == answer["raw"].split("```")[0].strip(),
                    "LiveCodeBench answer",
                )
        return reports, history, files.get("learning/summary.json")


def publish(path, root):
    reports, history, summary = read(path)
    out = root / "imported"
    out.mkdir(exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    table = [
        "## Imported calibration",
        "",
        "| Attempt | Suite | Correct | Pass@1 | Gate |",
        "|---|---|---:|---:|---|",
    ]
    for report in reports:
        for suite, v in report["scores"].items():
            name = report["template"]
            table.append(
                f"| {name} | {suite} | {v['correct']}/{v['total']} | {v['percent']:.2f}% | {v['passed']} |"
            )
            ax.bar(name + "\n" + suite, v["percent"], color="#246787")
            ax.plot([name + "\n" + suite], [v["published"]], "D", color="#db7248")
    ax.set(
        ylim=(0, 100),
        ylabel="Pass@1 (%)",
        title="Base calibration • diamonds show published scores",
    )
    fig.tight_layout()
    fig.savefig(out / "calibration.png")
    plt.close(fig)
    table += ["", "![Calibration](imported/calibration.png)", ""]
    with zipfile.ZipFile(path) as archive:
        key = "Temper-results/live/base/summary.json"
        if key in archive.namelist():
            live = json.loads(archive.read(key))
            table += ["| LiveCodeBench | Solved | Pass@1 |", "|---|---:|---:|"]
            for k in ("all", "easy", "medium", "hard"):
                r = live[k]
                table.append(f"| {k} | {r['solved']}/{r['n']} | {r['pass_at_1']:.2%} |")
            table.append("")
    if history:
        (out / "summary.json").write_text(json.dumps(summary))
        (out / "metrics.jsonl").write_text(
            "".join(json.dumps(x) + "\n" for x in history)
        )
        subprocess.run(
            [sys.executable, str(Path(__file__).with_name("curves.py")), str(out)],
            check=True,
        )
        table += [
            f"Learning log records {summary['groups']} groups, {summary['updates']} updates and mean reward {summary['mean_reward']:.4f}.",
            "",
            "![Learning](imported/learning.png)",
        ]
    else:
        table.append("Training metrics unavailable. No learning claim.")
    with open(path, "rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    (out / "reports.json").write_text(
        json.dumps(dict(sha256=digest, attempts=reports), indent=2)
    )
    for file in ["STATUS.md", "README.md"]:
        p = root / file
        start = "<!-- imported -->"
        end = "<!-- end imported -->"
        text = p.read_text() if p.exists() else ""
        if start in text:
            text = text.split(start)[0] + text.split(end, 1)[1].lstrip()
        p.write_text(
            start
            + "\n"
            + "\n".join(table)
            + f"\n\nSource SHA256 `{digest}`. The original project snapshot follows.\n"
            + end
            + "\n\n"
            + text
        )


if __name__ == "__main__":
    publish(Path(sys.argv[1]), Path.cwd())
