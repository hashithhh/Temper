# Temper · code-model post-training

Follow the [revised placement scope](SCOPE.md) for current requirements and deferrals. It takes precedence over the original phase list where they differ.

[Start here](START_HERE.md) · [Claim ledger](docs/evidence.md) · [Offline demo](docs/demo.md) · [Current résumé wording](docs/resume.md)

Do small GRPO updates help a coding model solve more tasks? The first CPU pilot used arithmetic prompts. The current study compares GRPO and rejection SFT on a screened MBPP split under a [locked training budget](docs/comparison-plan.md). GPU calibration passed on an RTX 4050. See [calibration and CPU comparison](docs/fp16.md) and [STATUS.md](STATUS.md) before quoting results.

## FP16 base calibration

On the pinned 0.5B checkpoint, greedy FP16 reached 92/164 HumanEval+ and 162/378 MBPP+, clearing both prespecified gates. The same dated LiveCodeBench release_v6 cohort scored 7/182, including 6/45 easy. These are base-model outcomes, not a training effect. See [raw calibration, uncertainty and failure analysis](docs/fp16.md).

## LiveCodeBench release_v6 • CPU INT8 base model

[Full evaluation protocol](docs/livecodebench.md) · [Run configuration](study/lcb-cpu/plan.json) · [Per-problem verdicts](study/lcb-cpu/scores.json) · [Independent tally](logs/v6-verify.json)

| Difficulty | Solved | Greedy pass@1 |
|---|---:|---:|
| All | 0/182 | 0% |
| Easy only | 0/45 | 0% |
| Medium | 0/55 | 0% |
| Hard | 0/82 | 0% |

A second scoring pass reproduced every verdict. The [summary](logs/v6-scores.log) records 102 wrong outputs, 47 runtime errors, 29 syntax errors, 3 import failures and 1 timeout. Of the 182 generated answers, 40 reached the token cap and 13 were empty or exactly the placeholder comment. Of 70 LeetCode submissions, 40 omitted the literal class declaration prefix `class Solution`. These flags can overlap. They do not establish the cause of the zero score.

The base model used dynamic INT8 CPU inference with a 256-token cap. The [sandbox controls](logs/v6-controls.log) are separate from model outcomes. The CPU and GPU settings differ, so the cause of the score difference is unknown. Trained-arm results are **not run**. The older pilot below used a different protocol and different data.

## 24-problem pilot sanity check, not evidence

Each model generated one greedy answer per question. These adapters came from the original CPU pilot, not MBPP training. The same seven tasks passed in every row. There is no evidence here of a general improvement.

| Qwen2.5-Coder-0.5B-Instruct | HumanEval+ slice | MBPP+ slice | LiveCodeBench slice | Total | Hit token cap |
|---|---:|---:|---:|---:|---:|
| Base | 3/8 | 3/8 | 1/8 | 7/24 | 9 |
| Rejection-sampling SFT | 3/8 | 3/8 | 1/8 | 7/24 | 9 |
| GRPO | 3/8 | 3/8 | 1/8 | 7/24 | 8 |

[Per-problem scores](study/scores.json) · [Aggregate log](logs/public.json) · [Second scoring pass](logs/rescore.log) · [Method and limitations](docs/protocol.md)

![Greedy outcomes on public problems](study/outcomes.png)

The adapters were trained on eight original prompts. [Pilot logs](results/grpo/summary.json) and the [SFT log](results/sft/summary.json) show different token totals. This comparison is neither compute-matched nor a multi-seed pass@k estimate. The subsets are small, the completions are capped and pretraining overlap is possible. WASI differs from native Python. EvalPlus checks replay serialized values from the guest. This is not an official leaderboard evaluation.

## Reproduce on Linux

Use Python 3.12 and a fresh environment. Commands run from this repository. Public datasets are downloaded into a sibling data directory. Candidate execution requires the pinned WASI image. The pinned EvalPlus checkout provides sanitization and the evaluation oracle. Run sandbox tests in a separate interpreter before importing Torch.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
git clone https://github.com/evalplus/evalplus.git ../evalplus-source
git -C ../evalplus-source checkout 26d6d00bb1fd0fa37f39c99d5290da67891d1c5e
python -m pip install --no-deps ../evalplus-source
python fetch.py
python live_dates.py
python prepare.py
python reward.py
bash verify_pending.sh
python score.py base sft grpo
python recheck.py
python analyze.py
python report.py results
python verify.py results
```

To recreate greedy answers instead of replaying saved outputs, use the following in a fresh checkout after setup, then rerun the scoring commands. The CPU pilot used BF16 inference. The GPU notebook uses FP16 training.

```bash
python -c "from huggingface_hub import snapshot_download; from temper import MODEL,REV; snapshot_download(MODEL,revision=REV,local_dir='../model',allow_patterns=['*.json','model.safetensors'])"
mkdir -p original
mv study/base.jsonl study/sft.jsonl study/grpo.jsonl original/
CUDA_VISIBLE_DEVICES='' python public_run.py ../model grpo base sft
```

To reproduce the original adapters, run `OUTPUT=replica bash run.sh` with the model available, then point public_run.py at the replica folder in place of results. See [pilot notes](docs/legacy.md). The original arithmetic interpreter is retained only for reproducibility.

## Local study and alternative notebook route

The 128-token pilot produced nine updates and 85 capped answers out of 128. A 192-token replication stopped after eight uniform-reward groups. The [concise prompt pilot](logs/local/concise/summary.json) then produced eleven updates and 55 capped answers in 128 attempts. The second half scored lower on different prompts. These observations motivated the budget and do not establish generalization. See the [comparison protocol](docs/comparison-plan.md) for exclusions, seeds and the primary contrast.

For CPU checks without model weights, run `bash check_fixtures.sh` on Linux with libseccomp, NumPy and Matplotlib. The [workflow](.github/workflows/cpu.yml) also has an optional manual dataset replay. [Local fixture log](logs/local/ci/fixture.log) and [dataset checks](logs/local/ci/dataset.log) record local runs.

Open [the self-contained GPU notebook](notebooks/02_Temper_Calibrate.ipynb) on a free T4 with Internet and run all cells. Download Temper-results.zip. This stage measures reward, entropy, KL, completion lengths, gradient norms, step timings and peak allocated VRAM. A flat curve triggers review before any comparison or scale-up. A rising training curve alone cannot establish a held-out gain. Local CUDA calibration and [pilot recovery](logs/local/concise/verified.json) passed. The matched comparison is in progress. Larger models and speedup experiments are deferred.

The data audit retained 207 of 374 MBPP training prompts after screening and filtering. Every retained reference passed. See [split](logs/split.json), [reference checks](logs/oracles.jsonl) and [unit tests](logs/full-tests.log). A reference check confirms the supplied examples work, not that they catch every wrong answer.

## Sources

[DeepSeekMath and GRPO](https://arxiv.org/abs/2402.03300) · [TRL](https://github.com/huggingface/trl/tree/v0.24.0) · [EvalPlus](https://github.com/evalplus/evalplus) · [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) · [Yue et al. on RL and pass@k](https://arxiv.org/abs/2504.13837) · [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) · [CPython WASI](https://github.com/vmware-labs/webassembly-language-runtimes) · [Qwen](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct). The fenced-code extraction pattern was adapted from [Coding-RL](https://github.com/ziwenx1973/Coding-RL). Its MIT notice is in LICENSE.

[GRPO derivation](docs/grpo_explained.md) · [Run notebook source validation](validate_notebook.py)

## CPU path check

[Raw steps](logs/preflight/metrics.jsonl) show a single nonzero update on two MBPP prompts. Five of eight completions reached the cap. Neither group was sampled after the update, so this cannot demonstrate learning. The short diagnostic and the longer CPU check used the same first prompt. Its reference returns a key by position, while several candidates treated the position as a key. With a constant reward, changing the learning rate alone cannot help.

Reproduce the longer check after downloading the pinned model:

```bash
python learn.py --cpu-smoke --model ../model --groups 2 --out replay-check
python curves.py replay-check
```

[CPU profiler](logs/preflight/step2-profile.txt) covered generation and update in the captured run. The notebook now profiles update operators only to reduce host memory overhead. Separate synchronized wall timers cover rollout, verification and update. The GPU trial uses fresh adapters and does not resume the CPU checkpoint.

## Provisional résumé line

Implemented a PyTorch GRPO loss and verified its gradients against TRL on fixed inputs. The 24-problem subset is a pilot sanity check, not evidence.

## Calibration and recovery
Use Kaggle Save Version → Save & Run All with Internet enabled and a free T4. See [the audit](docs/dedup.md) for borderline matches. The first code cell evaluates both full Plus suites before training. The sandbox requires Linux and libseccomp and fails closed. Each attempt is scored independently against the [Qwen technical report](https://arxiv.org/pdf/2409.12186#page=21). Inspect calibration/gate.json and the two diagnostics files if a retry was necessary. A completed notebook version can contain a blocked experiment. Check run.log before interpreting outputs.

The training process publishes an atomic checkpoint every four prompt groups and at termination. To resume, reuse the working folder or attach your saved Temper-results folder and set RESUME in the first cell. Loss of a VM and its unsaved storage is unrecoverable. CPU fixtures in the test log are synthetic and do not represent training results.

## Working with a returned calibration archive

Run these commands after setup. Keep the original ZIP unchanged. The importer reads JSON records and checks checkpoint file presence without deserializing weights. Structural validation cannot authenticate a run.

```bash
python ingest.py Temper-results.zip
python passk.py
python live_dates.py
bash verify_pending.sh
```

The importer regenerates the current report at the top of README.md and STATUS.md and writes plots under imported/. Incomplete or inconsistent archives fail validation. The historical pilot stays separate. Its [bootstrap replay](logs/pilot-passk.json) gives a descriptive 95% interval of 12.5%–50% for each model. Higher k is not run. [Chen et al.](https://arxiv.org/abs/2107.03374) give the estimator used by passk.py. For each problem and seed the code subtracts the fraction of all-failure subsets from one. It averages seeds per problem before resampling problem IDs. The interval is conditional on these seeds.

| Notebook | Requires | Output to inspect | GPU result |
|---|---|---|---|
| [Compare](notebooks/03_Compare.ipynb) | Passed calibration ZIP | comparison.json, passk.png, per-arm metrics and done.json | local run in progress |
| [Reward audit](notebooks/04_Reward_Audit.ipynb) | Passed calibration ZIP | gaps.json and both suspects files | not run |
| [Scale](notebooks/05_Scale.ipynb) | Same ZIP and comparison.json | selection.json, probe.json, scaled.json or aborted.json | deferred |
| [Profile](notebooks/06_Profile.ipynb) | Passed calibration ZIP | timing.json, raw.json, step.json and operators.txt | not run |

Attach the original ZIP as a private Kaggle input and choose a free T4 with Internet enabled. Save Version → Save & Run All. To resume attach the prior stage output folder as well. Use only your own saved outputs. Check run.log, error.txt and aborted.json before relying on a completed notebook version. A failed calibration or flat initial reward blocks the later stages.

[Experiment configuration](stages.py) fixes equal training rollout tokens for both trained arms. The frozen base has no training updates. Evaluation tokens are separate. Selection uses a validation split carved from the screened MBPP training pool. It does not measure full EvalPlus performance. The split is shared across seeds. The scaling result would be exploratory because the same validation tasks select the method. Suspected shortcuts require inspection. Profiling covers one cold step. See [the release_v6 protocol](docs/livecodebench.md) and [all selected dates](logs/live-dates.json). The 2025-01-01 inclusive window follows the public model release. It makes no assumption about the precise pretraining cutoff.
