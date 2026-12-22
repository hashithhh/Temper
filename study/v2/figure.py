"""Replay the amended v2 task bootstrap and draw the README figure offline."""
import argparse
import csv
import json
from math import ceil, comb, floor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Design constants from the protocol and amendment. The CSV records passes, not the denominator.
ATTEMPTS = 8
DRAWS = 10_000
BOOTSTRAP_SEED = 42
ARMS = {"base": "Frozen", "sft": "Rejection SFT", "grpo": "GRPO"}
PAIRS = ("grpo-sft", "grpo-base", "sft-base")


def load_counts(report):
    primary = report["paired"]["grpo-sft"]["1"]
    tasks = sorted(primary["improved"] + primary["regressed"] + primary["tied"])
    seeds = sorted(primary["per_seed"])
    cells = {}
    with (HERE / "counts.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["task"], row["seed"], row["arm"]
            passes = int(row["passes"])
            if key in cells or not 0 <= passes <= ATTEMPTS:
                raise ValueError(f"Duplicate or invalid cell: {key}")
            cells[key] = passes
    expected = {(t, s, a) for t in tasks for s in seeds for a in ARMS}
    if cells.keys() != expected or len(set(tasks)) != len(tasks):
        raise ValueError("Task, seed or arm mismatch between counts and comparison")
    return {a: np.array([[cells[t, s, a] for s in seeds] for t in tasks]) for a in ARMS}


def replay(counts, report):
    # Match passk.py's lexicographic task order. Reuse each draw across arms.
    n = len(counts["base"])
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(DRAWS, n))

    def check(values, recorded, label):
        by_task = values.mean(axis=1)
        lo, hi = np.quantile(by_task[draws].mean(axis=1), [0.025, 0.975])
        result = np.array([by_task.mean(), lo, hi])
        np.testing.assert_allclose(result, [recorded["mean"], *recorded["ci95"]],
                                   rtol=0, atol=1e-12, err_msg=label)
        return result * 100

    estimates = {}
    for k in (1, 4, 8):
        # Probability of at least one pass among k draws without replacement.
        lookup = np.array([1 - comb(ATTEMPTS - c, k) / comb(ATTEMPTS, k)
                           for c in range(ATTEMPTS + 1)])
        scores = {arm: lookup[cells] for arm, cells in counts.items()}
        row = estimates[k] = {}
        for arm, values in scores.items():
            row[arm] = check(values, report["results"][arm][str(k)], f"{arm} pass@{k}")
        for pair in PAIRS:
            a, b = pair.split("-")
            row[pair] = check(scores[a] - scores[b], report["paired"][pair][str(k)],
                              f"{pair} pass@{k}")
    return estimates


def draw(row, total):
    import matplotlib as mpl
    from matplotlib.figure import Figure

    ink, muted, accent, grid = "#142b42", "#455b71", "#006b61", "#d4dfe6"
    fig = Figure(figsize=(12, 3.3), facecolor="white")
    table = fig.add_axes([0, 0, 1, 1])
    table.set(xlim=(0, 1), ylim=(0, 1))
    table.axis("off")

    def label(x, y, text, color=ink, bold=False, align="left", size=14):
        table.text(x, y, text, va="center", ha=align, color=color, fontsize=size,
                   weight="bold" if bold else "normal")

    label(.025, .86, "Sampled pass@1", bold=True, size=16)
    label(.355, .86, "Paired differences", bold=True, size=16)
    label(.975, .86, "Percentage points · 95% CI", muted, align="right")
    table.axvline(.33, .09, .91, color=grid)
    table.axhline(.74, .025, .975, color=grid)
    ys = [.62, .42, .22]
    for arm, y in zip(reversed(ARMS), ys):
        primary = arm == "grpo"
        color = accent if primary else ink
        label(.025, y, ARMS[arm], color, primary)
        label(.303, y, f"{row[arm][0]:.2f}%", color, primary, "right")
    label(.025, .065, f"{total:,} attempts per arm", muted, size=12)

    ax = fig.add_axes([.53, .12, .21, .60])
    left = min(0, floor(min(row[p][1] for p in PAIRS)))
    right = max(0, ceil(max(row[p][2] for p in PAIRS)))
    ax.set(xlim=(left, right), ylim=(-.5, 2.5), yticks=[])
    ax.spines[:].set_visible(False)
    ticks = range(left, right + 1)
    ax.set_xticks(ticks, [f"{x:+d}" if x else "0" for x in ticks])
    ax.tick_params(length=0, labelsize=12, colors=muted)
    for x in ticks:
        ax.axvline(x, color=muted if x == 0 else grid, lw=1.3 if x == 0 else .7)
    for i, (pair, y) in enumerate(zip(PAIRS, ys)):
        mean, lo, hi = row[pair]
        color = accent if i == 0 else muted
        names = [ARMS[a].replace("Rejection ", "") for a in pair.split("-")]
        label(.355, y, " − ".join(names), color, i == 0, size=13)
        ax.errorbar(mean, 2 - i, xerr=[[mean - lo], [hi - mean]], fmt="o",
                    color=color, lw=2.5, capsize=5, capthick=2, markersize=8)
        label(.975, y, f"{mean:+.2f}  [{lo:+.2f}, {hi:+.2f}]", color, i == 0,
              "right", size=13)

    with mpl.rc_context({"svg.hashsalt": "temper-v2"}):
        fig.savefig(HERE / "results.png", dpi=180)
        fig.savefig(HERE / "results.svg", metadata={"Date": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify only, without Matplotlib")
    args = parser.parse_args()
    report = json.loads((HERE / "comparison.json").read_text())
    counts = load_counts(report)
    estimates = replay(counts, report)
    tasks, seeds = counts["base"].shape
    total = tasks * seeds * ATTEMPTS
    print(f"v2: {tasks} tasks × {seeds} fixed seeds × {ATTEMPTS} attempts per arm")
    for arm, name in ARMS.items():
        print(f"{name}: {counts[arm].sum():,}/{total:,} passes ({estimates[1][arm][0]:.2f}%)")
    for pair in PAIRS:
        mean, lo, hi = estimates[1][pair]
        print(f"{pair} pass@1: {mean:+.2f} pp (paired 95% CI {lo:+.2f} to {hi:+.2f})")
    covered = ", ".join(f"{name} {np.count_nonzero(counts[arm])}/{tasks * seeds}"
                        for arm, name in ARMS.items())
    print(f"pass@8 task-seed pairs solved: {covered}")
    print(f"grpo-sft pass@8: {estimates[8]['grpo-sft'][0]:+.2f} pp (descriptive)")
    print("All arm and paired means and intervals match comparison.json at k = 1, 4, 8.")
    if not args.check:
        draw(estimates[1], total)


if __name__ == "__main__":
    main()
