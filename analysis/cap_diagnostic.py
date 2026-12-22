"""Isolate the LiveCodeBench token cap on fixed length-sorted FP16 batches.

Run --plan before seeing GPU outcomes. Run --generate after the official
512-token job and --score in a separate interpreter without torch imports.
"""
import argparse
import hashlib
import json
from pathlib import Path

from gate import REV, tokenizer_source


def read(p):
    return json.loads(p.read_text())


def selection():
    from lcb_generate import MODEL, AutoTokenizer, prompt, prompts

    tok = AutoTokenizer.from_pretrained(tokenizer_source(MODEL), revision=REV)
    rows = sorted(prompts(), key=lambda r: len(prompt(tok, r)))
    assert len(rows) == 182
    # Three intact batches at the beginning, middle and end of the full batches.
    selected = [r for start in (0, 88, 176) for r in rows[start:start+4]]
    keys = [r["question_id"] for r in selected]
    report = dict(revision=REV, batch=4, limits=[256, 512], greedy=True,
                  ids=keys, prompt_sha256={
                      k: hashlib.sha256(prompt(tok, row).encode()).hexdigest()
                      for k, row in zip(keys, selected, strict=True)
                  })
    return tok, selected, report


def generate_short(out, plan):
    from lcb_generate import MODEL, AutoModelForCausalLM, generate, torch

    tok, selected, report = selection()
    assert plan == report
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REV, dtype=torch.float16
    ).eval().cuda()
    generate(model, tok, selected, out, REV + "-fp16", batch=4, limit=256)


def score(short, full, plan):
    from live_eval import cases, check

    for folder, limit in [(short, 256), (full, 512)]:
        assert read(folder / "plan.json") == dict(
            identity=REV + "-fp16", greedy=True, batch=4, limit=limit)
    official = {r["id"]: r["verdict"] for r in read(full / "scores.json")}
    results = {}
    with open("../data/v6/selected.jsonl") as stream:
        for task in map(json.loads, stream):
            k = task["question_id"]
            if k not in plan["ids"]:
                continue
            first, second = [read(d / (k + ".json")) for d in (short, full)]
            for obj in (first, second):
                assert obj["id"] == k and obj["code"] == obj["raw"].split("```")[0].strip()
            fn = json.loads(task["metadata"]).get("func_name") if task["starter_code"] else None
            results[k] = dict(tokens=[first["tokens"], second["tokens"]],
                              prefix=second["raw"].startswith(first["raw"]),
                              identical=first["raw"] == second["raw"],
                              short=check(first["code"], cases(task), fn),
                              full=official[k])
    assert set(results) == set(plan["ids"])
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", action="store_true")
    group.add_argument("--generate", type=Path)
    group.add_argument("--score", nargs=2, type=Path)
    args = parser.parse_args()
    if args.plan:
        print(json.dumps(selection()[2], indent=2))
    else:
        plan = read(Path("logs/local/cap-plan.json"))
        if args.generate:
            generate_short(args.generate, plan)
        else:
            score(*args.score, plan)
