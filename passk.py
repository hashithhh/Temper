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


def paired(samples, *, n_tasks=24):
    arms, seeds, ks, n_tries = ("base", "sft", "grpo"), (17, 42, 91), (1, 4, 8, 16), 16
    if not isinstance(samples, dict) or set(samples) != set(arms):
        raise ValueError("need exactly keys base, sft, grpo")
    tasks = None
    for arm in arms:
        by_seed = samples[arm]
        if not isinstance(by_seed, dict) or set(by_seed) != set(seeds) or any(type(s) is not int for s in by_seed):
            raise ValueError(f"{arm}: need integer seeds exactly 17, 42, 91")
        for s in seeds:
            rows = by_seed[s]
            if not isinstance(rows, dict) or len(rows) != n_tasks or any(type(t) is not str for t in rows):
                raise ValueError(f"{arm}/{s}: need {n_tasks} string task IDs")
            if tasks is None:
                tasks = sorted(rows)
            elif set(rows) != set(tasks):
                raise ValueError(f"{arm}/{s}: mismatched task IDs")
            for t in tasks:
                a = rows[t]
                if (
                    not isinstance(a, (list, tuple))
                    or len(a) != n_tries
                    or any(not isinstance(v, (bool, int, np.bool_, np.integer)) or v not in (0, 1) for v in a)
                ):
                    raise ValueError(f"{arm}/{s}/{t}: need {n_tries} binary outcomes")
    est = {
        arm: {
            k: np.array([[estimate(n_tries, int(sum(samples[arm][s][t])), k) for t in tasks] for s in seeds])
            for k in ks
        }
        for arm in arms
    }
    out = {}
    for a, b in (("grpo", "sft"), ("grpo", "base"), ("sft", "base")):
        res = out[f"{a}-{b}"] = {}
        for k in ks:
            d = est[a][k] - est[b][k]
            delta = d.mean(axis=0)
            r = interval(delta)
            r["per_seed"] = {str(s): float(m) for s, m in zip(seeds, d.mean(axis=1))}
            r["improved"] = [t for t, x in zip(tasks, delta) if x > 1e-12]
            r["regressed"] = [t for t, x in zip(tasks, delta) if x < -1e-12]
            r["tied"] = [t for t, x in zip(tasks, delta) if abs(x) <= 1e-12]
            res[str(k)] = r
    return out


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
