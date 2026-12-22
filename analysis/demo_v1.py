"""Offline evidence tour. Reads local records without importing ML libraries."""
from pathlib import Path
from collections import Counter
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / path).read_text())


def check(ok, label):
    if not ok:
        raise ValueError(label)


def main():
    gate = load("logs/local/prefill.json")
    with zipfile.ZipFile(ROOT / "study/fp16/calibration.zip") as archive:
        scores = json.loads(archive.read("calibration/prefill/scores.json"))
    check(len(scores) == len(set(r["id"] for r in scores)) == 542, "calibration IDs")
    print("Frozen model   |   greedy decoding")
    for name, entry in gate["scores"].items():
        tasks = [s for s in scores if s["id"].split("/")[0] == name]
        passed = sum(s["status"] == 0 for s in tasks)
        check((passed,len(tasks)) == (entry["correct"], entry["total"]), name)
        label = "MBPP+" if name == "Mbpp" else name+"+"
        print(f"{label:16} {passed:3}/{len(tasks)}    gate {entry['required']}")

    tasks = {r["id"] for r in load("logs/live-dates.json")["selected"]}
    for label,folder in (("INT8 · 256","study/lcb-cpu"),("FP16 · 512","study/fp16/live")):
        data = load(folder+"/scores.json")
        check(len(tasks) == len(data) == 182 and {r["id"] for r in data} == tasks, label)
        count = Counter(r["verdict"] for r in data)
        check(count["pass"] == load(folder+"/summary.json")["all"]["solved"], label)
        print(f"{label:16} {count['pass']:3}/182    LiveCodeBench")

    print("\nTraining-only GRPO pilots   |   seed 42")
    for label, folder, prefix in [("Original 128","", "pilot-"),
                                  ("Original 192","cap192/",""),("Concise 192","concise/","")]:
        path = ROOT / "logs/local" / folder
        rows = list(map(json.loads, (path/(prefix+"metrics.jsonl")).read_text().splitlines()))
        summary = json.loads((path/(prefix+"summary.json")).read_text())
        mixed = sum(len(set(r["rewards"])) > 1 for r in rows)
        capped = sum(r["truncated"] for r in rows)
        updates = sum(r["updated"] for r in rows)
        n = sum(len(r["rewards"]) for r in rows)
        check((mixed, capped, updates, n) == tuple(summary[k] for k in
              ("mixed","truncated","updates","answers")), label)
        print(f"{label:16} {mixed:2} mixed groups  {updates:2} updates  {capped:2}/{n} capped")

    report = ROOT / "study/matched/analysis.json"
    if not report.exists():
        print("\nMatched comparison unavailable in this snapshot.")
        return
    data = json.loads(report.read_text())
    print("\nGRPO minus rejection SFT   |   24 tasks, 3 seeds, paired 95% intervals")
    for k in ("1","4","8","16"):
        r = data["paired"]["grpo-sft"][k]
        delta = data["sampled"]["grpo"][k]["mean"] - data["sampled"]["sft"][k]["mean"]
        check(abs(delta-r["mean"]) < 1e-10, k)
        lo,hi = r["ci95"]
        print(f"pass@{k:2}  {delta*100:+.2f} pp    [{lo*100:+.2f}, {hi*100:+.2f}]")


if __name__ == "__main__":
    main()
