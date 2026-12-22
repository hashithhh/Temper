"""Derive every public smoke metric from per-problem records."""

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from public_run import tasks


def main():
    rows = json.loads(Path("study/scores.json").read_text())
    ids = [k for k, q, r in tasks()]
    assert len(rows) == 72 and len(set(ids)) == 24
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    report = {}
    grid = []
    for name in ("base", "sft", "grpo"):
        answers = [
            json.loads(x)
            for x in Path("study/" + name + ".jsonl").read_text().splitlines()
        ]
        sub = [r for r in rows if r["model"] == name]
        assert ids == [r["id"] for r in sub] == [r["id"] for r in answers]
        assert all((r["verdict"] == "pass") == (r["passed"] == r["tests"]) for r in sub)
        passed = np.array([int(r["verdict"] == "pass") for r in sub])
        grid.append(passed)
        report[name] = dict(
            solved=int(sum(passed)),
            by_suite=passed.reshape(3, 8).sum(1).tolist(),
            n=len(sub),
            truncated=sum(x["truncated"] for x in answers),
            solved_ids=[r["id"] for r in sub if r["verdict"] == "pass"],
        )
    from matplotlib.colors import ListedColormap

    ax.imshow(
        grid, aspect="auto", cmap=ListedColormap(["#e6e9ec", "#00796b"]), vmin=0, vmax=1
    )
    ax.set_yticks(range(3), ["Base", "Rejection SFT", "GRPO"])
    ax.set_xticks(
        range(24), [i.split("/")[-1] for i in ids], rotation=55, ha="right", fontsize=8
    )
    for i in range(23):
        ax.axvline(i + 0.5, color="white", lw=3 if i in [7, 15] else 1)
    for i, t in enumerate(["HumanEval+", "MBPP+", "LiveCodeBench"]):
        ax.text(3.5 + 8 * i, -0.72, t, ha="center", weight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.suptitle("One greedy answer per task   /   teal = all checks passed", y=1.05)
    fig.savefig("study/outcomes.png", dpi=170, bbox_inches="tight")
    Path("logs/public.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
