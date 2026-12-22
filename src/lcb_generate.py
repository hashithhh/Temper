"""One deterministic answer per problem. Only prompts and starter signatures enter the model."""

import json, sys, torch, time, os
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from gate import REV, tokenizer_source

MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"


def prompt(tok, r):
    spec = (
        "Implement this interface exactly, including class Solution.\n"
        + r["starter_code"]
        if r["starter_code"]
        else "Read standard input and print the required output. Do not print explanations."
    )
    msg = (
        "Solve the following problem in Python. Return a complete program in one Python code block.\n"
        + r["question_content"]
        + "\n"
        + spec
    )
    return (
        tok.apply_chat_template(
            [dict(role="user", content=msg)], tokenize=False, add_generation_prompt=True
        )
        + "```python\n"
    )


def generate(model, tok, rows, dest, identity, batch=4, limit=512):
    dest.mkdir(parents=True, exist_ok=True)
    plan = dict(identity=identity, limit=limit, batch=batch, greedy=True)
    if (dest / "plan.json").exists() and json.loads(
        (dest / "plan.json").read_text()
    ) != plan:
        raise ValueError("generation plan changed")
    (dest / "plan.json").write_text(json.dumps(plan))
    pending = [
        (r["question_id"], prompt(tok, r))
        for r in rows
    ]
    pending.sort(key=lambda p: len(p[1]))
    tok.padding_side = "left"
    cfg = GenerationConfig(
        do_sample=False,
        max_new_tokens=limit,
        pad_token_id=tok.pad_token_id,
        eos_token_id=[tok.eos_token_id, tok.pad_token_id],
        stop_strings=["```"],
    )
    with torch.inference_mode():
        for i in range(0, len(pending), batch):
            chunk = pending[i : i + batch]
            if all((dest / (k + ".json")).is_file() for k, _ in chunk):
                continue
            start = time.monotonic()
            x = tok(
                [q for k, q in chunk],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            ).to(model.device)
            gen = model.generate(**x, generation_config=cfg, tokenizer=tok)[
                :, x.input_ids.shape[1] :
            ]
            for (k, _), y in zip(chunk, gen):
                raw = tok.decode(y, skip_special_tokens=True)
                p = dest / (k + ".json")
                if p.exists():
                    if json.loads(p.read_text())["raw"] != raw:
                        raise ValueError("partial batch replay changed")
                    continue
                tmp = p.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps(
                        dict(
                            id=k,
                            raw=raw,
                            code=raw.split("```")[0].strip(),
                            tokens=int((y != tok.pad_token_id).sum()),
                        )
                    )
                )
                tmp.replace(p)
            print(
                "batch",
                i,
                len(chunk),
                gen.shape[1],
                time.monotonic() - start,
                flush=True,
            )


def prompts():
    with open("../data/v6/selected.jsonl") as f:
        return [
            {k: r[k] for k in ("question_id", "question_content", "starter_code")}
            for r in map(json.loads, f)
        ]


if __name__ == "__main__":
    cpu = sys.argv[1] == "cpu"
    if cpu:
        torch.set_num_threads(5)
    src = "../model" if cpu else MODEL
    model = AutoModelForCausalLM.from_pretrained(
        src, revision=REV, dtype=torch.float32 if cpu else torch.float16
    ).eval()
    tok = AutoTokenizer.from_pretrained(tokenizer_source(src, REV), revision=REV)
    if cpu:
        model = torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
        )
    else:
        model = model.to("cuda")
    generate(
        model,
        tok,
        prompts(),
        Path(sys.argv[2]),
        REV + ("-cpu-int8" if cpu else "-fp16"),
        batch=26 if cpu else 4,
        limit=256 if cpu else 512,
    )
