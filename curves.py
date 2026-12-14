"""Check raw counts and plot only actual observations."""

import sys, json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

path = Path(sys.argv[1])
rows = list(map(json.loads, (path / "metrics.jsonl").read_text().splitlines()))
s = json.loads((path / "summary.json").read_text())
assert s["groups"] == len(rows)
assert s["updates"] == sum(x["updated"] for x in rows)
assert s["tokens"] == sum(x["tokens"] for x in rows)
assert np.isclose(s["mean_reward"], np.mean([v for x in rows for v in x["rewards"]]))
for x in rows:
    x["reward"] = np.mean(x["rewards"])
fig, axs = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
for ax, (k, title) in zip(
    axs.flat,
    [
        ("reward", "Hidden-test reward"),
        ("entropy", "Entropy in nats per token"),
        ("kl", "Sampled KL per token"),
        ("length", "Mean completion tokens"),
    ],
):
    y = np.array([x[k] for x in rows])
    assert np.isfinite(y).all()
    x = np.arange(1, len(y) + 1)
    ax.plot(x, y, "o-", ms=4, lw=1, color="#5c8d9c")
    if len(y) >= 4:
        ax.plot(
            x[3:],
            np.convolve(y, np.ones(4) / 4, "valid"),
            color="#1a4c49",
            lw=2,
            label="4-group mean",
        )
        ax.legend()
    ax.set_title(title, loc="left")
    ax.set_xlabel("Prompt group")
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    if k == "reward":
        ax.set_ylim(-0.05, 1.05)
fig.savefig(path / "learning.png", dpi=140)
print(json.dumps(s, indent=2))
