"""Only the pinned, unmodified Instruct checkpoint. No adapter, no training."""

import gzip, json, os, sys, time
from pathlib import Path
import torch
from gate import tokenizer_source
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
REV = "ea3f2471cf1b1f0db85067f1ef93848e38e88c25"


def prompt(tok, q):
    if os.getenv("TEMPER_TEMPLATE") == "chat":
        return tok.apply_chat_template(
            [
                dict(
                    role="user",
                    content="Return a complete Python implementation with all imports. Preserve the exact function name. Output Python only without markdown or tests.\n"
                    + q,
                )
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    user = (
        "Please provide a self-contained Python script that solves the following problem in a markdown code block:\n```\n"
        + q.strip()
        + "\n```\n"
    )
    prefix = "Below is a Python script with a self-contained function that solves the problem and passes corresponding tests:\n```python\n"
    return tok.apply_chat_template(
        [
            dict(role="user", content=user),
            dict(role="assistant", content=prefix + "<SPLIT>\n```\n"),
        ],
        tokenize=False,
    ).split("<SPLIT>")[0]


def main():
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True, parents=True)
    cuda = torch.cuda.is_available()
    torch.set_num_threads(5)
    model_id = MODEL if cuda else "../model"
    t = AutoTokenizer.from_pretrained(tokenizer_source(model_id, REV), revision=REV, padding_side="left")
    m = (
        AutoModelForCausalLM.from_pretrained(
            model_id, revision=REV, dtype=torch.float16 if cuda else torch.float32
        )
        .to("cuda" if cuda else "cpu")
        .eval()
    )
    rows = []
    for f in ["h", "m"]:
        for r in map(json.loads, gzip.open("../data/" + f + ".gz")):
            key = r["task_id"].replace("/", "-")
            if not (dest / (key + ".json")).exists():
                rows.append((key, prompt(t, r["prompt"])))
    rows.sort(key=lambda p: len(p[1]))
    b = 4 if cuda else 24
    start = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(rows), b):
            batch = rows[i : i + b]
            x = t(
                [q for k, q in batch],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            ).to(m.device)
            cfg = GenerationConfig(
                do_sample=False,
                max_new_tokens=1024,
                pad_token_id=t.pad_token_id,
                eos_token_id=[t.eos_token_id, t.pad_token_id],
                stop_strings=None
                if os.getenv("TEMPER_TEMPLATE") == "chat"
                else ["```"],
            )
            gen = m.generate(**x, generation_config=cfg, tokenizer=t)[
                :, x.input_ids.shape[1] :
            ]
            for (key, q), y in zip(batch, gen):
                text = t.decode(y, skip_special_tokens=True)
                p = dest / (key + ".json")
                tmp = p.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps(
                        dict(
                            id=key.replace("-", "/"),
                            revision=REV,
                            template=os.getenv("TEMPER_TEMPLATE", "prefill"),
                            raw=text,
                            device=m.device.type,
                            truncated=int((y != t.pad_token_id).sum()) >= 1024
                            and "```" not in text,
                        )
                    )
                )
                tmp.replace(p)
            print(
                i + len(batch),
                gen.shape,
                round(time.monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
