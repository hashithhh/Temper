# Temper

**Given equal numbers of generated training tokens, does GRPO beat rejection-sampling SFT on the first try?**

**Yes, in v2.** GRPO led rejection SFT by **+1.69 percentage points at sampled pass@1** (paired 95% CI +0.77 to +2.67) on **200 held-out MBPP+ tasks** with **three fixed seeds** (17, 42 and 91). Both methods trained Qwen2.5-Coder-0.5B-Instruct on a [6 GB RTX 4050 Laptop GPU](logs/local/device.log).

![v2 sampled pass@1 and paired differences. GRPO scored 34.54%, rejection SFT 32.85% and frozen 32.25%. Only the SFT versus frozen interval crosses zero.](study/v2/results.png)

Rejection SFT’s difference from frozen was **+0.60 points** (95% CI −0.38 to +1.58). That interval includes zero. GRPO’s lead over rejection SFT narrowed to **+0.83 points at pass@8**, calculated before rounding the arm scores.

[Full v2 results](docs/v2-results.md) · [Counts](study/v2/counts.csv) · [Paired estimates](study/v2/comparison.json)

## How it works

- **Sample.** The [sampler](training/stages.py#L211) normally draws four Python answers per training prompt at temperature 1 with a 192-token cap. Rejection SFT samples from the frozen model. GRPO samples from the current policy.
- **Grade.** [Training assertions](src/reward.py) run in [CPython-WASI](src/wasm_runner.py). For [held-out evaluation](training/comparison_v2.py), separate [Linux workers](src/sandbox_lock.py) enforce resource limits and a seccomp allowlist before running [MBPP+ tests](evaluation/judge.py).
- **Update.** Rejection SFT fits only passing answers by maximizing their token log probabilities. GRPO weights each answer by its reward relative to the group and penalizes divergence from the frozen model. A group of all passes or all failures gives GRPO no update.
- **Match the budget.** Each [training run](study/v2/training.json) generated 245,760 tokens, including stop tokens and discarded answers, excluding padding. The methods used the same [screened training pool](docs/comparison-plan-v2.md). Update counts and training time could differ.

## What Temper implements from scratch

Temper implements the [PyTorch GRPO loss](src/temper.py), [sampling and update loop](training/stages.py), [grader integration](training/comparison_v2.py), [checkpoint recovery](src/recovery.py) and [paired statistics](analysis/passk.py). [Tests](tests/test_temper.py) compare the loss and gradients with TRL on fixed inputs.

To fit the GPU, the loop keeps one FP16 model and trains [rank-8 LoRA adapters](training/stages.py#L200). Disabling the adapters gives the frozen reference without a second model copy. Transformers loads the model and generates tokens. PEFT supplies LoRA.

## Verify v2 in one command

From the repository root, run the [offline demo](demo.py) with Python 3 alone.

```bash
python3 -I -S demo.py
```

The demo recomputes pass@1, pass@4 and pass@8 from the counts. GRPO beat SFT on 65 tasks, lost on 42 and tied on 93 by seed-averaged pass@1. The Python and NumPy random generators produce different bootstrap draws, so the demo labels both intervals.

For the exact recorded bootstrap and report tables, run `python verify_v2.py` with [NumPy](requirements-ci.txt). The [verifier](verify_v2.py) resamples paired tasks 10,000 times and checks all three arms, contrasts, seed differences and task splits. It needs no model or dataset. It cannot regrade answers or recover adapter norms from hashes.

Run `python study/v2/figure.py --check` for the [figure data](study/v2/figure.py). Omit `--check` with Matplotlib installed to rebuild the PNG and [SVG](study/v2/results.svg).

## Limits

- The [2026-12-16 amendment](docs/v2-amendment-2026-12-16.md) cut attempts from 16 to 8 per task, arm and seed after training and before evaluation. Fewer attempts can widen uncertainty. The study could no longer estimate pass@16.
- Sampled pass@1 estimates the chance that one random answer passes. For pass@8, a task counts as solved for a given seed if at least one of its eight answers passes. The smaller gap at pass@8 is descriptive. The study did not track distinct solution strategies.
- The interval measures task uncertainty conditional on three fixed seeds. The study covers one 0.5B model and one benchmark family. The sampler and objective changed together, so the study cannot separate their effects. The [seed checks](docs/v2-results.md#robustness-post-hoc) are exploratory. The [task screen](docs/v2-pool.json) cannot rule out pretraining exposure.
- [Cap rates](docs/v2-results.md#base-calibration) differed by arm. Capped and duplicate answers stayed in the denominator. Passing the available tests does not guarantee correctness on other inputs.

## Earlier study · v1

[v1 was inconclusive](docs/comparison.md). On 24 internal tasks, GRPO minus rejection SFT was −0.87 points at sampled pass@1 (paired 95% CI −2.08 to +0.26). Both the task pool and training budget changed in v2, so the studies cannot isolate the effect of a larger budget.

[Offline walkthrough](docs/demo.md) · [Linux setup and recovery](docs/reproduce.md) · [Claim audit](docs/claim-audit.md)

## Repository map

- [src/](src/) contains the loss, training helpers and sandbox runtimes. [training/](training/) runs the studies and [evaluation/](evaluation/) prepares inputs and grades answers.
- [analysis/](analysis/) contains statistics and historical replays. [study/](study/) and [logs/](logs/) hold the saved evidence.
- [tests/](tests/) contains CPU checks. [scripts/](scripts/) builds the [notebooks](notebooks/) and releases. See [Linux setup](docs/reproduce.md#cpu-setup) for the pinned fixture environment.

## Sources and attribution

Designed and built by Hashith Alakunta.

[DeepSeekMath](https://arxiv.org/abs/2402.03300) introduces GRPO. [TRL](https://github.com/huggingface/trl/tree/v0.24.0) supplies a fixed-input reference. For pass@k and sampling budgets see [Chen et al.](https://arxiv.org/abs/2107.03374) and [Yue et al.](https://arxiv.org/abs/2504.13837).

[Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) · [Technical report, page 21](https://arxiv.org/pdf/2409.12186#page=21) · [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) · [EvalPlus](https://github.com/evalplus/evalplus) · [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) · [CPython WASI](https://github.com/vmware-labs/webassembly-language-runtimes)

The fenced-code extraction pattern was adapted from [Coding-RL](https://github.com/ziwenx1973/Coding-RL). Its MIT notice is in [LICENSE](LICENSE).

[![CPU checks](https://github.com/hashithhh/Temper/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/hashithhh/Temper/actions/workflows/cpu.yml)
