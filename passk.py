"""Chen et al. 2021, https://arxiv.org/abs/2107.03374. Resample problems, never individual attempts."""

from math import comb
import json
from pathlib import Path
from collections import defaultdict
import numpy as np


def estimate(n, c, k):
    if any(type(v) != int for v in (n, c, k)) or not (0 <= c <= n and 1 <= k <= n):
        raise ValueError((n, c, k))
    return 1 - comb(n - c, k) / comb(n, k)


def interval(values, seed=42, reps=10000):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("invalid sample")
    rng = np.random.default_rng(seed)
    samples = rng.choice(a, (reps, len(a)), replace=True).mean(axis=1)
    return dict(
        mean=float(a.mean()), ci95=np.quantile(samples, [0.025, 0.975]).tolist()
    )


def stats(samples):
    # model -> seed -> problem -> sequence of Boolean outcomes
    result = {}
    expected = None
    for model, seeds in samples.items():
        out = result[model] = {}
        for rows in seeds.values():
            if expected is None:
                expected = set(rows)
            if set(rows) != expected:
                raise ValueError("mismatched problems")
        for k in (1, 4, 8, 16):
            if any(len(a) < k for rows in seeds.values() for a in rows.values()):
                out[str(k)] = "not run"
                continue
            by_problem = [
                np.mean(
                    [
                        estimate(len(rows[p]), int(sum(rows[p])), k)
                        for rows in seeds.values()
                    ]
                )
                for p in sorted(expected)
            ]
            out[str(k)] = interval(by_problem)
    return result


if __name__ == "__main__":
    data = defaultdict(lambda: {"pilot": {}})
    for r in json.loads(Path("study/scores.json").read_text()):
        a = data[r["model"]]["pilot"]
        if r["id"] in a:
            raise ValueError("duplicate pilot")
        a[r["id"]] = [r["verdict"] == "pass"]
    for model, d in data.items():
        assert sorted(k for k, v in d["pilot"].items() if v[0]) == sorted(
            json.loads(Path("logs/public.json").read_text())[model]["solved_ids"]
        )
    print(
        json.dumps(
            dict(
                label="pilot sanity check, not evidence",
                sampling="greedy, one output per problem",
                bootstrap=dict(unit="problem", reps=10000, seed=42),
                results=stats(data),
            ),
            indent=2,
        )
    )
