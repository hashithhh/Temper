"""Regenerate cost, overlap and uncertainty summaries from a fully replayed comparison."""
from pathlib import Path
import hashlib
import json
import sys

from analysis.passk import estimate, interval, paired, stats

ARMS = ("base", "sft", "grpo")
SEEDS = (17, 42, 91)
K = (1, 4, 8, 16)
LABELS = ("Frozen", "Rejection SFT", "GRPO")
COLORS = ("#546780", "#087e78", "#b45309")


def read(p):
    return json.loads(p.read_text())


def write(p, data):
    p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def contrast(a, b):
    if not a or set(a) != set(b):
        raise ValueError("greedy cohort mismatch")
    diff = [a[i] - b[i] for i in sorted(a)]
    return dict(**interval(diff), improved=sorted(i for i in a if a[i] > b[i]),
                regressed=sorted(i for i in a if a[i] < b[i]),
                both=sorted(i for i in a if a[i] and b[i]))


def describe(root):
    sampled, greedy, costs = {}, {}, {}
    expected = read(root / "comparison.json")
    if expected["seeds"] != list(SEEDS) or expected["budget"] != 24576:
        raise ValueError("wrong experiment")
    for method in ARMS:
        sampled[method], greedy[method] = {}, {}
        for seed in SEEDS:
            tag = f"{method}-{seed}"
            folder = root / tag
            done = read(folder / "done.json")
            replay = read(folder / "replayed.json")
            if replay["sha256"] != hashlib.sha256((folder / "done.json").read_bytes()).hexdigest():
                raise ValueError("stale replay " + tag)
            for name, sha in done["hashes"].items():
                p = (folder / name).resolve()
                if not p.is_relative_to(folder.resolve()) or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
                    raise ValueError(name)
            if (done["training_tokens"] != (0 if method == "base" else 24576)
                    or read(folder / "plan.json")["calibration"] != expected["calibration"]
                    or done["accounting"]["optimized"] + done["accounting"]["untrained"] != done["training_tokens"]):
                raise ValueError(tag)
            sampled[method][seed] = done["outcomes"]
            scores = read(folder / "live/scores.json")
            greedy[method][seed] = {}
            for subset, n in (("all", 182), ("easy", 45), ("medium", 55), ("hard", 82)):
                cohort = {r["id"]: int(r["verdict"] == "pass") for r in scores
                          if subset == "all" or r["difficulty"] == subset}
                if len(cohort) != n or sum(cohort.values()) != done["live"][subset]["solved"]:
                    raise ValueError("inconsistent live scores")
                greedy[method][seed][subset] = cohort
            costs[tag] = dict(**done["accounting"], generated=done["training_tokens"],
                sampled=done["evaluation_tokens"], greedy=done["live_tokens"],
                reused_greedy=method == "base", session_wall_s=done["session_wall_s"],
                sampled_verdicts=replay["sampled_verdicts"], greedy_verdicts=done["live"]["all"]["verdicts"],
                duplicate_samples=replay["duplicates"], capped_samples=replay["truncated"])
    if expected["paired"] != paired(sampled) or expected["results"] != stats(sampled):
        raise ValueError("stale comparison")
    per_seed, transfer, differences = {}, {}, {}
    for method in ARMS:
        per_seed[method], transfer[method] = {}, {}
        for seed in SEEDS:
            per_seed[method][str(seed)] = {
                str(k): sum(estimate(16, sum(a), k) for a in sampled[method][seed].values())/24
                for k in K}
        for subset in ("all", "easy", "medium", "hard"):
            cells = [greedy[method][s][subset] for s in SEEDS]
            if any(set(row) != set(cells[0]) for row in cells) or (
                    method == "base" and any(row != cells[0] for row in cells)):
                raise ValueError("unmatched greedy cohorts")
            transfer[method][subset] = dict(
                **interval([sum(row[i] for row in cells)/3 for i in sorted(cells[0])]),
                solved=[sum(row.values()) for row in cells], n=len(cells[0]))
    for a,b in (("grpo","sft"), ("grpo","base"), ("sft","base")):
        delta = differences[a+"-"+b] = {}
        for subset in ("all", "easy", "medium", "hard"):
            def mean_scores(arm):
                return {i: sum(greedy[arm][s][subset][i] for s in SEEDS)/3
                        for i in greedy[arm][SEEDS[0]][subset]}
            delta[subset] = dict(**contrast(mean_scores(a), mean_scores(b)),
                by_seed={str(s):contrast(greedy[a][s][subset], greedy[b][s][subset]) for s in SEEDS})
    return dict(costs=costs, per_seed=per_seed, transfer=transfer, greedy_deltas=differences,
                sampled=expected["results"], paired=expected["paired"])


def plot(report, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"axes.spines.top":False, "axes.spines.right":False,
                         "axes.titleweight":"bold", "font.size":10})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    ax, diff, seeds, live = axes.flat
    x = np.arange(4)
    for j, (arm, label, color) in enumerate(zip(ARMS, LABELS, COLORS)):
        values = [report["sampled"][arm][str(k)] for k in K]
        ax.plot(x, [100*v["mean"] for v in values], "o-", color=color, label=label)
        lo, hi = np.array([v["ci95"] for v in values]).T * 100
        ax.fill_between(x, lo, hi, color=color, alpha=.1)
        seeds.plot(np.arange(3)+(j-1)*.075, [100*report["per_seed"][arm][str(s)]["1"] for s in SEEDS],
                   "o", markersize=8, label=label, color=color)
        for i,key in enumerate(("all","easy","medium","hard")):
            v = report["transfer"][arm][key]
            pos = i + (j-1)*.2
            live.vlines(pos, *[100*t for t in v["ci95"]], color=color, linewidth=2)
            live.plot(pos, 100*v["mean"], "o", color=color)
    for i,k in enumerate(K):
        v = report["paired"]["grpo-sft"][str(k)]
        diff.vlines(i, *[100*t for t in v["ci95"]], color="#334155", linewidth=2)
        diff.plot(i, 100*v["mean"], "o", color=COLORS[-1])
    diff.axhline(0, color="#64748b", lw=1, linestyle="--")
    ax.set(title="Held-out MBPP · 24 tasks", ylabel="Sampled pass@k (%)", xlabel="Attempts k", xticks=x, xticklabels=K)
    diff.set(title="GRPO minus rejection SFT", ylabel="Paired difference (pp)", xlabel="Attempts k", xticks=x, xticklabels=K)
    seeds.set(title="Sensitivity to seed", ylabel="Sampled pass@1 (%)", xticks=range(3), xticklabels=SEEDS)
    live.set(title="LiveCodeBench · greedy transfer", ylabel="Greedy pass@1 (%)", xticks=x,
             xticklabels=["All (182)", "Easy (45)", "Medium (55)", "Hard (82)"])
    for a in axes.flat:
        a.grid(axis="y", alpha=.16)
    ax.legend(frameon=False)
    fig.suptitle("Temper   /   Fixed rollout budget    •    95% task bootstrap intervals", fontsize=14)
    fig.savefig(dest, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    root, dest = map(Path, sys.argv[1:3])
    report = describe(root)
    dest.mkdir(exist_ok=True, parents=True)
    write(dest/"analysis.json", report)
    plot(report, dest/"comparison.png")
