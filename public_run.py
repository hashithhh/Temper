"""Greedy, fixed-order benchmark subset. No grading data sent to the model."""

import gzip, json, itertools, time, sys
from pathlib import Path

D = Path("../data")


def tasks():
    for key in ["h", "m"]:
        with gzip.open(D / (key + ".gz")) as f:
            for r in itertools.islice(map(json.loads, f), 8):
                yield (
                    r["task_id"],
                    r["prompt"]
                    + "\nImplement "
                    + r["entry_point"]
                    + " in Python. Return the complete function including its definition.",
                    r,
                )
    with open(D / "l.jsonl") as f:
        for r in itertools.islice(
            (
                x
                for x in map(json.loads, f)
                if x["difficulty"] == "easy"
                and not x["starter_code"]
                and x["contest_date"].startswith("2025-01")
            ),
            8,
        ):
            yield (
                r["question_id"],
                r["question_content"] + "\nRead stdin and print the answer.",
                r,
            )


if __name__ == "__main__":
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
    from peft import PeftModel

    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    modelpath = sys.argv[1]
    tok = AutoTokenizer.from_pretrained(modelpath, padding_side="left")
    rows = list(tasks())
    prompts = [
        tok.apply_chat_template(
            [
                dict(
                    role="system",
                    content="Write concise Python 3 code only, no explanation or examples.",
                ),
                dict(role="user", content=q),
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for k, q, r in rows
    ]
    assert len(rows) == 24
    for name in sys.argv[2:]:
        out = Path("study") / (name + ".jsonl")
        if out.exists():
            raise FileExistsError(out)
        model = AutoModelForCausalLM.from_pretrained(
            modelpath, dtype=torch.bfloat16
        ).to(device)
        if name not in ["base", "large"]:
            model = PeftModel.from_pretrained(model, "results/" + name + "/adapter")
        model.eval()
        start = time.monotonic()
        with torch.inference_mode(), out.open("x") as f:
            for a, b in [(0, 16), (16, 24)]:
                x = tok(
                    prompts[a:b],
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to(device)
                cfg = GenerationConfig(
                    do_sample=False,
                    max_new_tokens=128,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=[tok.eos_token_id, tok.pad_token_id],
                )
                y = model.generate(**x, generation_config=cfg)[
                    :, x.input_ids.shape[1] :
                ]
                for row, ids in zip(rows[a:b], y, strict=True):
                    print(
                        json.dumps(
                            dict(
                                id=row[0],
                                answer=tok.decode(ids, skip_special_tokens=True),
                                tokens=int((ids != tok.pad_token_id).sum()),
                                truncated=not any(
                                    int(t) in cfg.eos_token_id for t in ids.tolist()
                                ),
                            )
                        ),
                        file=f,
                        flush=True,
                    )
                print(name, b, round(time.monotonic() - start, 1), flush=True)
        del model
