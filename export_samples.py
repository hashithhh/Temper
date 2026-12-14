"""Generate samples for external evaluators. This module never executes generated code."""

import argparse
import json
from pathlib import Path
from tasks import FENCE


def build_request(row, benchmark):
    if benchmark == "livecodebench":
        starter = row.get("starter_code") or ""
        instruction = (
            "Implement the supplied interface.\n" + starter
            if starter.strip()
            else "Read standard input and write standard output."
        )
        return str(row["question_id"]), row["question_content"] + "\n" + instruction
    return row["task_id"], row[
        "prompt"
    ] + "\nImplement the exact function signature and include its definition."


def formatted(key, solutions, benchmark):
    if benchmark == "livecodebench":
        return [{"question_id": key, "code_list": solutions}]
    return [{"task_id": key, "solution": s} for s in solutions]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=["humaneval", "mbpp", "livecodebench"])
    parser.add_argument("tasks", type=Path, help="Public prompts in JSONL format")
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    if args.samples < 1 or args.tokens < 1:
        parser.error("Positive sample and token counts required")
    if args.output.exists():
        parser.error("Choose a new output path")
    rows = [
        build_request(json.loads(s), args.benchmark)
        for s in args.tasks.read_text().splitlines()
        if s.strip()
    ]
    if not rows or len(set(k for k, _ in rows)) != len(rows):
        parser.error("Empty manifest or duplicate IDs")
    import torch
    from temper import MODEL, REV
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if device == "cpu" or torch.cuda.is_bf16_supported()
        else torch.float32
    )
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=dtype).to(
        device
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    out = []
    with torch.inference_mode():
        for key, q in rows:
            x = tok.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": "Return only complete executable Python code.",
                    },
                    {"role": "user", "content": q},
                ],
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(device)
            solutions = []
            for _ in range(args.samples):
                y = model.generate(
                    x,
                    attention_mask=torch.ones_like(x),
                    max_new_tokens=args.tokens,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    top_k=0,
                    repetition_penalty=1.0,
                )
                t = tok.decode(y[0, x.size(1) :], skip_special_tokens=True)
                m = FENCE.search(t)
                solutions.append((m.group(1) if m else t).strip())
            out.extend(formatted(key, solutions, args.benchmark))
    with args.output.open("x") as f:
        if args.benchmark == "livecodebench":
            json.dump(out, f)
        else:
            for row in out:
                print(json.dumps(row), file=f)


if __name__ == "__main__":
    main()
