"""Post hoc paired bootstrap for a crossed design. No model or grader required."""
import csv
from pathlib import Path
import numpy as np

with Path(__file__).with_name("counts.csv").open() as stream:
    rows = list(csv.DictReader(stream))
tasks = sorted({r["task"] for r in rows})
seeds = [17, 42, 91]
arms = ["base", "sft", "grpo"]
by_key = {(r["task"], int(r["seed"]), r["arm"]): int(r["passes"]) for r in rows}
if len(tasks) != 200 or len(by_key) != len(rows) or len(rows) != 1800:
    raise ValueError("Incomplete or duplicated cells")
counts = np.array([[[by_key[t, s, a] for a in arms] for s in seeds] for t in tasks])
diff = counts[:, :, [2, 2]] - counts[:, :, [1, 0]]
print("seed, GRPO minus SFT, GRPO minus frozen (pp)")
for s, pair in zip(seeds, diff.mean(axis=0) * 100 / 8):
    print(s, *pair)
rng = np.random.default_rng(42)
# Each sampled seed is shared across all sampled tasks. Preserve arm pairing.
draws = []
for _ in range(10000):
    ti = rng.integers(200, size=200)
    si = rng.integers(3, size=3)
    draws.append(diff[ti][:, si].mean(axis=(0, 1)) * 100 / 8)
print("95% percentile intervals (pp)", np.percentile(draws, [2.5, 97.5], axis=0))
for arm in arms:
    cells = [r for r in rows if r["arm"] == arm]
    cap = sum(int(r["at_cap"]) for r in cells)
    print(arm, cap, cap * 100 / 4800, "flagged", sum(int(r["truncated"]) for r in cells))

# Nested sensitivity check for a task population with seeds sampled within task.
rng = np.random.default_rng(42)
nested = []
for _ in range(10000):
    ti = rng.integers(200, size=(200, 1))
    si = rng.integers(3, size=(200, 3))
    nested.append(diff[ti, si].mean(axis=(0, 1)) * 100 / 8)
print("Nested intervals (pp)", np.percentile(nested, [2.5, 97.5], axis=0))
