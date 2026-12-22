"""Verify the amended v2 comparison and all reproducible report table entries."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from math import comb
from pathlib import Path

import numpy as np

from demo import ARMS, ATTEMPTS, KS, ROOT, SEEDS, read_counts

PAIRS = ("grpo-sft", "grpo-base", "sft-base")
DRAWS = 10_000


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: got {actual!r}, expected {expected!r}")


def replay(tasks, counts, recorded):
    # Compute from the sufficient statistics without inventing an order of passes.
    n = len(tasks)
    draws = np.random.default_rng(42).integers(n, size=(DRAWS, n))

    def estimate(values):
        by_task = values.mean(axis=1)
        bounds = np.quantile(by_task[draws].mean(axis=1), [0.025, 0.975])
        return dict(mean=float(by_task.mean()), ci95=bounds.tolist())

    results = {arm: {"16": "not run"} for arm in ARMS}
    paired = {pair: {} for pair in PAIRS}
    for k in KS:
        lookup = np.array([1 - comb(ATTEMPTS - c, k) / comb(ATTEMPTS, k)
                           for c in range(ATTEMPTS + 1)])
        scores = {arm: lookup[values] for arm, values in counts.items()}
        for arm, values in scores.items():
            results[arm][str(k)] = estimate(values)
        for pair in PAIRS:
            a, b = pair.split("-")
            diff = scores[a] - scores[b]
            delta = diff.mean(axis=1)
            row = paired[pair][str(k)] = estimate(diff)
            row["per_seed"] = {str(s): float(d) for s, d in zip(SEEDS, diff.T.copy().mean(axis=1))}
            for label, mask in (("improved", delta > 1e-12), ("regressed", delta < -1e-12),
                                ("tied", abs(delta) <= 1e-12)):
                row[label] = [t for t, keep in zip(tasks, mask) if keep]

    for section, expected in (("results", results), ("paired", paired)):
        check(set(recorded[section]), set(expected), section)
        for name, rows in expected.items():
            saved = recorded[section][name]
            check(set(saved), set(rows), name)
            for k, row in rows.items():
                label = f"comparison.json {name} pass@{k}"
                if k == "16":
                    check(saved[k], row, label)
                    continue
                check(set(saved[k]), set(row), label)
                for field, value in row.items():
                    check(saved[k][field], value, f"{label} {field}")
    return results, paired


def sensitivity(counts, nested):
    # Each replicate shares task indices across arms. Crossed draws also share
    # the same seed indices across tasks. Nested draws resample seeds per task.
    diff = np.stack([counts["grpo"] - counts[a] for a in ("sft", "base")], axis=-1)
    n, seeds, _ = diff.shape
    rng = np.random.default_rng(42)
    draws = np.empty((DRAWS, 2))
    for i in range(DRAWS):
        tasks = rng.integers(n, size=(n, 1))
        indices = rng.integers(seeds, size=(n if nested else 1, seeds))
        draws[i] = diff[tasks, indices].mean(axis=(0, 1)) * 100 / ATTEMPTS
    return np.percentile(draws, [2.5, 97.5], axis=0).T


def tables(results, paired, counts, cells, training):
    for arm, name in ARMS.items():
        yield [name, *(f"{results[arm][str(k)]['mean'] * 100:.2f}%" for k in KS)]

    for pair in PAIRS[1:]:
        first, fourth, eighth = (paired[pair][str(k)] for k in KS)
        lo, hi = first["ci95"]
        yield [pair, f"{first['mean'] * 100:+.2f} pp", f"{lo * 100:+.2f} to {hi * 100:+.2f} pp",
               f"{fourth['mean'] * 100:+.2f} pp", f"{eighth['mean'] * 100:+.2f} pp"]

    runs = [(arm, str(s)) for arm in ("sft", "grpo") for s in SEEDS]
    check(set(training), {f"{a}-{s}" for a, s in runs}, "training runs")
    for arm, seed in runs:
        run = training[f"{arm}-{seed}"]
        check(run["tokens"], 245_760, f"{arm}-{seed} budget")
        yield [arm, seed, f"{run['tokens']:,}", str(run["updates"])]

    for s in SEEDS:
        yield [str(s), *(f"{paired[p]['1']['per_seed'][str(s)] * 100:+.4f}" for p in PAIRS[:2])]
    for name, nested in (("Hierarchical", True), ("Crossed", False)):
        intervals = sensitivity(counts, nested)
        yield [f"{name} 95% CI", *(f"{lo:+.2f} to {hi:+.2f}" for lo, hi in intervals)]

    for arm, name in ARMS.items():
        rows = [v for (_, _, a), v in cells.items() if a == arm]
        cap = sum(v[1] for v in rows)
        total = len(rows) * ATTEMPTS
        # The report rounds 21.125% up to 21.13%.
        rate = (Decimal(cap * 100) / total).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
        yield [name, f"{cap:,}/{total:,}", f"{rate}%", f"{sum(v[2] for v in rows):,}"]


def verify(root):
    study = root / "study/v2"
    tasks = sorted(json.loads((root / "docs/v2-pool.json").read_text())["included"])
    cells = read_counts(study / "counts.csv", tasks)
    counts = {a: np.array([[cells[t, s, a][0] for s in SEEDS] for t in tasks]) for a in ARMS}
    recorded = json.loads((study / "comparison.json").read_text())
    results, paired = replay(tasks, counts, recorded)
    training = json.loads((study / "training.json").read_text())
    report = (root / "docs/v2-results.md").read_text()
    primary = paired["grpo-sft"]["1"]
    lo, hi = primary["ci95"]
    for value in (f"Mean difference: {primary['mean'] * 100:+.2f} percentage points.",
                  f"Paired task bootstrap 95% CI: {lo * 100:+.2f} to {hi * 100:+.2f} percentage points, {DRAWS:,} draws, seed 42."):
        if value not in report:
            raise ValueError(f"Missing v2-results.md primary estimate: {value}")

    actual = []
    for line in report.splitlines():
        if not line.startswith("|") or line.startswith("|---"):
            continue
        row = [c.strip() for c in line.strip("|").split("|")]
        if row[0] in ("Arm", "Contrast", "Seed"):
            continue
        if row[0] in ("sft", "grpo"):
            check(len(row), 5, "training columns")
            row.pop()  # Only the adapter digests are public, not the LoRA-B weights.
        actual.append(row)
    expected = list(tables(results, paired, counts, cells, training))
    check(len(actual), len(expected), "v2-results.md rows")
    for i, (row, target) in enumerate(zip(actual, expected), 1):
        check(row, target, f"v2-results.md data row {i}")
    print(f"v2 OK · {len(cells):,} cells, all comparison estimates, seed and task splits, "
          f"{len(expected)} table rows including both sensitivity intervals.")
    print("Training tokens and updates checked against training.json. "
          "LoRA-B norms require the private weights. No answers were regraded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Checkout containing docs/ and study/")
    verify(parser.parse_args().root)
