import json, sys, os, subprocess, re, ast
from collections import Counter
from pathlib import Path
from gate import REV, summarize, ids, evidence
from evaluation.judge import run, suite, sanitize


def extract(raw, key, template):
    if template == "prefill":
        block = raw.split("```")[0]
    else:
        match = re.search(r"```(?:python|py)?\s*(.*?)(?:```|$)", raw, re.S | re.I)
        block = match[1] if match else raw
    try:
        source = sanitize(block, entrypoint=key)
        tree = ast.parse(source)
        if not any(isinstance(t, ast.FunctionDef) and t.name == key for t in tree.body):
            return "", []
        imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        imports += [
            alias.name
            for n in ast.walk(tree)
            if isinstance(n, ast.Import)
            for alias in n.names
        ]
        return source, [i for i in imports if i and i not in sys.modules]
    except (SyntaxError, ValueError, RecursionError, IndexError):
        return "", []


def calibrate(root, nonce, offline=False):
    root.mkdir(exist_ok=True, parents=True)
    (root / "gate.json").unlink(missing_ok=True)
    if run() != 0:
        raise RuntimeError("Sandbox self-test failed")
    controls = {}
    for r in suite():
        k = r["task_id"]
        controls[k] = run(r)
        if controls[k]:
            print("reference", k, controls[k], flush=True)
    (root / "references.json").write_text(json.dumps(controls, indent=2))
    if any(v and (k, v) != ("HumanEval/32", 1) for k, v in controls.items()):
        raise RuntimeError("Unexpected sandbox control failure")
    for template in ("prefill", "chat"):
        dest = root / template
        if offline and template == "chat":
            raise RuntimeError(
                "Offline calibration below tolerance. A complete chat retry is required. Training remains blocked."
            )
        if not offline:
            subprocess.run(
                [sys.executable, "-u", "-m", "evaluation.generate_cal", str(dest)],
                env=dict(os.environ, TEMPER_TEMPLATE=template),
                check=True,
            )
        rows = []
        for r in suite():
            k = r["task_id"]
            obj = json.loads((dest / (k.replace("/", "-") + ".json")).read_text())
            if (obj["id"], obj["template"], obj["revision"], obj["device"]) != (
                k,
                template,
                REV,
                "cuda",
            ):
                raise ValueError(k)
            src, gaps = extract(obj["raw"], r["entry_point"], template)
            status = run(r, src) if src else 2
            if status in (81, 82, 83, 85):
                raise RuntimeError((k, status))
            rows.append(
                dict(
                    id=k,
                    source=src,
                    status=status,
                    missing_imports=gaps,
                    truncated=obj["truncated"],
                )
            )
        (dest / "scores.json").write_text(json.dumps(rows, indent=1))
        report = dict(
            **summarize(rows, ids()),
            evidence_sha256=evidence(
                template, rows, controls, lambda name: json.loads((dest / name).read_text())
            ),
            revision=REV,
            nonce=nonce,
            template=template,
            extraction_failures=sum(x["status"] == 2 for x in rows),
            truncated=sum(x["truncated"] for x in rows),
            possible_import_gaps=Counter(
                i for x in rows if x["status"] for i in x["missing_imports"]
            ),
            statuses=Counter(x["status"] for x in rows),
        )
        print(json.dumps(report, indent=2), flush=True)
        (dest / "diagnostics.json").write_text(json.dumps(report, indent=2))
        if report["passed"]:
            (root / "gate.json").write_text(json.dumps(report, indent=2))
            return
        print(
            "Below tolerance. Review blocked imports, missing entry points and truncation. No per-task mixing."
        )
    raise RuntimeError(
        "Both full passes below tolerance. Inspect diagnostics. GRPO blocked."
    )


if __name__ == "__main__":
    calibrate(Path(sys.argv[1]), sys.argv[2], "--offline" in sys.argv[3:])
