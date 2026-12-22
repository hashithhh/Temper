"""Independent check of the headline numbers from the released answer archive."""
from pathlib import Path
import hashlib
import json
import math
import zipfile
import numpy as np


def check(ok, name):
    if not ok:
        raise ValueError(name)


def validate(root):
    path = root/"comparison.zip"
    check(hashlib.sha256(path.read_bytes()).hexdigest() ==
          (root/"comparison.sha256").read_text().split()[0], "archive hash")
    metrics = json.loads((root/"analysis.json").read_text())
    answers = {}
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None and len(set(z.namelist())) == len(z.namelist()), "archive")
        def read(key):
            return json.loads(z.read(key))
        manifest = read("manifest.json")
        ids = sorted(map(str,manifest["17"][1]))
        check(len(set(ids)) == len(ids) == 24, "unique IDs")
        for arm in ("base","sft","grpo"):
            by_seed = []
            for seed in ("17","42","91"):
                prefix = arm+"-"+seed+"/"
                plan = read(prefix+"plan.json")
                check(plan["method"] == arm and plan["seed"] == int(seed), prefix)
                check([plan["train"],plan["held"]] == manifest[seed] and
                      sorted(map(str,plan["held"])) == ids and len(set(plan["train"]))==177 and
                      not set(plan["held"]) & set(plan["train"]), "split")
                done = read(prefix+"done.json")
                for filename, sha in done["hashes"].items():
                    check(hashlib.sha256(z.read(prefix+filename)).hexdigest()==sha,filename)
                if arm != "base":
                    rows = list(map(json.loads,z.read(prefix+"metrics.jsonl").splitlines()))
                    generated = sum(sum(r["token_counts"]) for r in rows)
                    check(generated == done["training_tokens"] == 24576, prefix+"tokens")
                    check(sum(r["updated"] for r in rows) > 0, prefix+"updates")
                record = []
                for task in ids:
                    row = read(prefix+"eval-"+task+".json")
                    check(str(row["id"]) == task and len(row["answers"]) == 16
                          and row["passed"] == [int(v=="pass") for v in row["reasons"]]
                          and len(row["passed"]) == 16, task)
                    record.append(sum(row["passed"]))
                by_seed.append(record)
            answers[arm] = np.array(by_seed)
    # Product of conditional failure probabilities without replacement, independent of passk.py.
    result = {}
    for k in (1,4,8,16):
        by_arm = {}
        for arm,c in answers.items():
            fails = np.ones(c.shape)
            for j in range(k):
                fails *= np.maximum(16-c-j,0)/(16-j)
            by_arm[arm] = 1-fails
            check(math.isclose(float(by_arm[arm].mean()),metrics["sampled"][arm][str(k)]["mean"]),arm)
        delta = by_arm["grpo"] - by_arm["sft"]
        draws = np.random.default_rng(42).integers(0,len(ids),size=(10000,len(ids)))
        bounds = np.percentile(delta.mean(axis=0)[draws].mean(axis=1),[2.5,97.5])
        paired = metrics["paired"]["grpo-sft"][str(k)]
        check(np.allclose(bounds,paired["ci95"],rtol=0,atol=1e-12) and
              abs(float(delta.mean())-paired["mean"])<1e-12, "contrast")
        result[str(k)] = dict(delta_pp=float(100*delta.mean()),ci95_pp=(100*bounds).tolist())
    return dict(samples=sum(a.size*16 for a in answers.values()),
                passes={k:int(a.sum()) for k,a in answers.items()},paired=result)


if __name__ == "__main__":
    print(json.dumps(validate(Path("study/matched")),indent=2))
