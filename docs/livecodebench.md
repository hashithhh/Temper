# LiveCodeBench release_v6

## Population and dates

The [Qwen team announced the full Qwen2.5-Coder family on 12 November 2024](https://qwenlm.github.io/blog/qwen2.5-coder-family/). Temper includes every question with a contest calendar date **on or after 1 January 2025**. This is a post-release evaluation window. It does not establish an exact training cutoff or guarantee that older variants of a problem were absent from training.

The [pinned Hugging Face builder](https://huggingface.co/datasets/livecodebench/code_generation_lite/blob/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/code_generation_lite.py) maps version_tag="release_v6" to test.jsonl through test6.jsonl. The local loader mirrors the builder's test split, validates each SHA-256 and parses contest_date as ISO datetime. This avoids executing downloaded dataset scripts. verify_release.py independently reads the upstream file list and compares every retained ID, date and difficulty with a calendar string filter. The label v6 alone can select just the final shard.

The previous selector operated on eight easy January standard-input tasks and then applied a later date boundary, leaving four. That selector is retained only inside the historical pilot replay. The current selector imposes no platform, difficulty, starter-code or sample-size limit.

| Source | Loaded | Retained |
|---|---:|---:|
| test.jsonl | 400 | 0 |
| test2.jsonl | 111 | 0 |
| test3.jsonl | 101 | 0 |
| test4.jsonl | 101 | 0 |
| test5.jsonl | 167 | 7 |
| test6.jsonl | 175 | 175 |
| **Total** | **1,055** | **182** |

The [manifest](../logs/live-dates.json) contains all IDs and dates, with 45 easy, 55 medium and 82 hard problems. [The overlap report](../logs/lcb-overlap.json) checks the screened training rows against all retained prompts. No exact function-name or word-trigram Jaccard match at or above 0.50 was found. That check cannot detect all semantic duplicates.

## Scoring

One greedy Python answer per task. Record pass@1 on all retained tasks, then compute the easy subgroup from the identical records. The denominator includes wrong, malformed, timed-out and truncated answers. A truncated program passes only if the resulting code still passes every test. Missing rows, duplicate IDs, inconsistent difficulty and sandbox startup failure block reporting.

The custom Linux evaluator follows [LiveCodeBench's Python grading conventions](https://github.com/LiveCodeBench/LiveCodeBench/blob/main/lcb_runner/evaluation/testing_util.py). It checks both public and private tests, stopping at the first failure per problem. Standard input is reset per case. Stripped output lines must match exactly or as equal sequences of decimal numbers. Functional tasks instantiate Solution and call the method named in metadata, using one JSON argument per input line. Test data is decoded without executing pickle instructions.

Each candidate runs in a separate process with restricted syscalls, closed file descriptors, no network, a 4 GiB address-space limit, 8 CPU seconds and 20 wall seconds per problem. These limits, import availability, prompt, extraction and decoding differ from the official leaderboard. The CPU run uses dynamic INT8 linear layers, FP32 activations outside quantized operations, a batch of 26 and a 256-token generation cap. The laptop and GPU notebooks use FP16 for the small model with a 512-token cap. The scaling notebook uses NF4. Compare only within matched configurations. CPU scores cannot open the calibration gate.

## Reproduction

Run from the project directory after [Linux setup](reproduce.md#cpu-setup). Provide a local unmodified Qwen/Qwen2.5-Coder-0.5B-Instruct snapshot at ../model for CPU reproduction, revision ea3f2471cf1b1f0db85067f1ef93848e38e88c25. A new output directory forces fresh generation. Replaying saved answers needs no weights.

```bash
export PYTHONPATH=src
python -m evaluation.fetch
python -m evaluation.live_dates
python -m analysis.verify_release
python -m unittest tests.test_dates tests.test_live_eval
python src/lcb_generate.py cpu study/reproduction
python src/live_eval.py study/reproduction
replay=$(mktemp -d)
cp -r study/lcb-cpu "$replay/live"
python src/live_eval.py "$replay/live"
cmp "$replay/live/scores.json" study/lcb-cpu/scores.json
```

Notebook 02 runs independent base evaluation. Notebooks 03–05 run the same dated suite for each evaluated arm and seed. Notebook 06 verifies the population but keeps evaluation outside profiling. Per-arm live/summary.json reports full, easy, medium and hard scores. The GPU launch ZIP from [pack_laptop.py](../scripts/pack_laptop.py) runs generation only. To process a returned laptop archive on Linux after data preparation, run `python -m evaluation.import_laptop Temper-GPU-answers.zip returned`. It scores the answers, checks the EvalPlus gate and writes returned/Temper-results.zip. A failed offline calibration requires a full chat retry in notebook 02 before training.
