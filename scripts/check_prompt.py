"""CPU wiring check only. No scores from this sample enter calibration."""

import gzip, json, torch
from evaluation.generate_cal import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, prompt

torch.set_num_threads(3)
print("CUDA available", torch.cuda.is_available(), flush=True)
tokenizer = AutoTokenizer.from_pretrained("../model", padding_side="left")
m = AutoModelForCausalLM.from_pretrained("../model", dtype=torch.float32).eval()
task = json.loads(next(gzip.open("../data/h.gz")))
s = prompt(tokenizer, task["prompt"])
print("Smoke only", task["task_id"], s, flush=True)
inputs = tokenizer(s, add_special_tokens=False, return_tensors="pt")
with torch.no_grad():
    y = m.generate(
        **inputs,
        generation_config=GenerationConfig(
            do_sample=False,
            max_new_tokens=128,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=[tokenizer.eos_token_id, tokenizer.pad_token_id],
            stop_strings=["```"],
        ),
        tokenizer=tokenizer,
    )
print(
    json.dumps(
        tokenizer.decode(y[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
    )
)
