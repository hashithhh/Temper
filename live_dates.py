"""Filter the historical pilot before any new LiveCodeBench reporting."""

import json, hashlib
from datetime import date, datetime
from pathlib import Path
from public_run import tasks, D


def after(value, bound):
    return datetime.fromisoformat(value).date() > bound


def select():
    meta = json.loads(Path("logs/checkpoint-dates.json").read_text())
    bound = max(datetime.fromisoformat(m["lastModified"]).date() for m in meta)
    with open(D / "l.jsonl", "rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    if checksum != "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5":
        raise ValueError("Dataset changed")
    manifest = dict(
        training_cutoff=None,
        reason="Exact training-data cutoff unverified. Strictly later than both pinned repository revisions, using calendar dates.",
        exclusive_bound=bound.isoformat(),
        sources=meta,
        release_source="https://qwenlm.github.io/blog/qwen2.5-coder-family/",
        dataset_sha256=checksum,
        selected=[],
        excluded=[],
    )
    for k, _, r in tasks():
        if "contest_date" not in r:
            continue
        selected = after(r["contest_date"], bound)
        manifest["selected" if selected else "excluded"].append(
            dict(id=k, contest_date=r["contest_date"], platform=r["platform"])
        )
    if not manifest["selected"]:
        raise ValueError("No qualifying problems")
    return manifest


def selected_tasks():
    allowed = {r["id"] for r in select()["selected"]}
    return ((k, q, r) for k, q, r in tasks() if k in allowed)


if __name__ == "__main__":
    result = select()
    Path("logs/live-dates.json").write_text(json.dumps(result, indent=2))
    print(result["exclusive_bound"], result["selected"])
    # Materialize prompts only. Keep hidden tests out of inference inputs.
    with Path('logs/live-prompts.jsonl').open('w') as prompts:
        for key,q,r in selected_tasks():
            print(json.dumps(dict(id=key,prompt=q,date=r['contest_date'])),file=prompts)
