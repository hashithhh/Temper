"""Offline Temper results from saved counts. Run with python3 -I -S demo.py."""
import csv
import json
from math import comb
from pathlib import Path
from random import Random
from statistics import mean, quantiles

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 42, 91)
ARMS = {"base": "Frozen", "sft": "Rejection SFT", "grpo": "GRPO"}
KS = (1, 4, 8)
ATTEMPTS = 8


def read_counts(path, tasks):
    cells = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["task"], int(row["seed"]), row["arm"]
            passes, cap, truncated = (int(row[k]) for k in ("passes", "at_cap", "truncated"))
            if key in cells or not (0 <= passes <= ATTEMPTS and 0 <= truncated <= cap <= ATTEMPTS):
                raise ValueError(f"Duplicate or invalid count for {key}")
            cells[key] = passes, cap, truncated
    expected = {(t, s, a) for t in tasks for s in SEEDS for a in ARMS}
    if len(tasks) != 200 or len(set(tasks)) != 200 or cells.keys() != expected:
        raise ValueError("Expected all 200 locked tasks × three seeds × three arms")
    return cells


def bootstrap(differences):
    # Resample whole tasks, keeping all three seeds and both arms together.
    rng = Random(42)
    n = len(differences)
    draws = (sum(rng.choices(differences, k=n)) / n for _ in range(10_000))
    cuts = quantiles(draws, n=40, method="inclusive")
    return cuts[0], cuts[-1]


def interval(bounds):
    lo, hi = bounds
    return f"[{100 * lo:+.2f}, {100 * hi:+.2f}] pp"


def main():
    study = ROOT / "study/v2"
    tasks = sorted(json.loads((ROOT / "docs/v2-pool.json").read_text())["included"])
    cells = read_counts(study / "counts.csv", tasks)
    print("Temper v2 | sampled pass@k on 200 MBPP+ tasks, 3 fixed seeds, 8 attempts")
    print(f"{'Arm':16}  pass@1    pass@4    pass@8")
    for arm, label in ARMS.items():
        counts = [c for (_, _, a), (c, _, _) in cells.items() if a == arm]
        scores = [mean(1 - comb(ATTEMPTS - c, k) / comb(ATTEMPTS, k) for c in counts)
                  for k in KS]
        print(f"{label:16}" + "  ".join(f"{score:8.2%}" for score in scores))

    def difference(t, s):
        return (cells[t, s, "grpo"][0] - cells[t, s, "sft"][0]) / ATTEMPTS

    by_task = [mean(difference(t, s) for s in SEEDS) for t in tasks]
    recorded = json.loads((study / "comparison.json").read_text())["paired"]["grpo-sft"]["1"]
    print(f"GRPO minus rejection SFT at pass@1   {100 * mean(by_task):+.2f} pp")
    print("Paired task bootstrap 95% CI (10,000 draws, seed 42)")
    print(f"  Recomputed (Python) {interval(bootstrap(by_task))}   Recorded (NumPy) {interval(recorded['ci95'])}")
    print("By seed   " + "   ".join(
        f"{s} {100 * mean(difference(t, s) for t in tasks):+.4f} pp" for s in SEEDS))
    wins = sum(x > 0 for x in by_task)
    losses = sum(x < 0 for x in by_task)
    print(f"Task wins/losses/ties   {wins}/{losses}/{len(tasks) - wins - losses}")

    history = json.loads((ROOT / "study/matched/analysis.json").read_text())
    old = history["paired"]["grpo-sft"]["1"]
    print("\nHistory | v1 on 24 internal tasks, 3 seeds")
    print(f"GRPO minus rejection SFT at pass@1   {100 * old['mean']:+.2f} pp "
          f"(recorded 95% CI {interval(old['ci95'])}, inconclusive)")


if __name__ == "__main__":
    main()
