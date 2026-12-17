# Temper

Designed and built by Hashith Alakunta.

[![CPU checks](https://github.com/hashithhh/Temper/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/hashithhh/Temper/actions/workflows/cpu.yml)

**Does GRPO beat rejection-sampling SFT when both get the same number of generated training tokens?**

## v2 amended result

**GRPO exceeded rejection SFT by 1.69 percentage points at sampled pass@1 (paired 95% CI +0.77 to +2.67) in the owner-approved eight-attempt evaluation.** The interval favors GRPO for these 200 tasks and three fixed seeds. The locked plan specified 16 attempts. The dated amendment retained all tasks, arms and seeds while halving attempts, so pass@16 is not estimated. [Full analysis, intervals, run hashes and limits](docs/v2-results.md) · [Amendment](docs/v2-amendment-2026-12-16.md)

| v2 arm | Sampled pass@1 | pass@4 | pass@8 |
|---|---:|---:|---:|
| Frozen | 32.25% | 51.81% | 59.17% |
| Rejection SFT | 32.85% | 52.59% | 59.33% |
| GRPO | 34.54% | 53.91% | 60.17% |

The v2 comparison sampled 8 attempts per task across 200 held-out tasks, 3 arms and 3 seeds. The primary interval is conditional on seeds 17, 42 and 91. pass@4 and pass@8 are descriptive.

[Reproduce](docs/reproduce.md) · [Full v2 results](docs/v2-results.md) · [v1 analysis](docs/comparison.md) · [Offline demo](docs/demo.md) · [Evidence ledger](docs/evidence.md)

GRPO mainly sharpened pass@1; the gap narrows at pass@8, consistent with RL concentrating the base model's existing distribution rather than adding new solutions.

That interpretation is a hypothesis. The experiment measured correctness and did not track distinct solution strategies.

## Limitations

The v2 evidence covers one 0.5B model, one benchmark family and three fixed seeds. The effect is modest and the gap narrows at pass@8. The primary interval measures task uncertainty. [Post hoc seed checks](docs/v2-results.md#robustness-post-hoc) also favor GRPO, with limited information about unseen seeds.

The 192-token cap was reached by 21.13% of frozen answers, 9.67% of SFT answers and 14.08% of GRPO answers. The [greedy calibration](docs/v2-results.md#base-calibration) used a different pool and length budget. The laptop stayed in balanced power mode because ACPI rejected performance mode.

## v1 comparison

v1 and v2 use different held-out pools; their numbers are not comparable.

| Model | Sampled pass@1 | pass@4 | pass@8 | pass@16 | Greedy LiveCodeBench solves |
|---|---:|---:|---:|---:|---:|
| Frozen | 21.18% | 37.32% | 45.07% | 52.78% | 7/182 |
| Rejection SFT | 21.79% | 37.38% | 44.51% | 51.39% | 7, 8, 7 of 182 |
| GRPO | 20.92% | 36.74% | 44.23% | 51.39% | 7, 7, 7 of 182 |

Sampled scores use **24 held-out MBPP training-pool tasks × 16 attempts × 3 seeds × 3 arms**. The separate greedy column uses all 182 dated LiveCodeBench tasks at a 512-token cap. The frozen greedy run was reused. Seed order is 17, 42, 91. Each trained run used 24,576 generated tokens on an RTX 4050 Laptop GPU with 6 GB VRAM.

![Pass curves, paired differences, seed variation and greedy transfer](study/matched/comparison.png)

**Why the budget matters.** Both methods generated 73,728 tokens across seeds. Rejection SFT optimized 13,749 tokens from passing completions. GRPO optimized 25,771 tokens from mixed-reward groups. Even with more tokens contributing to its objective, GRPO did not show a clear pass@1 gain. Total computation differs. [Cost, overlap, uncertainty and failure analysis](docs/comparison.md) · [Predeclared protocol](docs/comparison-plan.md)

## Try the evidence offline

From the repository root, with the [recorded Python environment](logs/local/ci/cpu-packages.txt), run the following command. It reads saved records without executing submissions or loading a model.

```bash
python3 -I -S demo.py
```

With NumPy installed, `python verify_comparison.py` checks the archive hash, splits, token totals and all four pass@k contrasts. It computes failure probabilities by sampling without replacement, independently of [the main implementation](passk.py).

## How the v1 study works

```mermaid
flowchart LR
    A[Screen MBPP and run controls] --> B[Calibrate FP16 base]
    B --> C[Training-only pilots]
    C --> D[Lock budget and split]
    D --> E[Frozen base]
    D --> F[Rejection SFT]
    D --> G[GRPO]
    E --> H[Paired evaluation]
    F --> H
    G --> H
    H --> I[Independent replay]
    I --> J[Reward audit and profiling]
```

- **Objective.** [PyTorch implementation](temper.py) with sample-standardized group rewards, answer masks, a frozen reference and a KL term. [Fixed-input parity tests](test_temper.py) check losses and gradients against TRL. Fresh single-step ratios equal one in the forward pass. The detached denominator preserves a nonzero derivative. [Derivation](docs/grpo_explained.md)
- **Data.** Screening retained 207/374 training prompts. A fixed shuffle held out 24. A second comparison screen removed six training tasks, leaving 177 eligible tasks. Pilot task 965 resembled validation task 933. No pilot adapter entered comparison. Semantic and pretraining overlap remain possible. [Data audit](docs/dedup.md) · [Partition](partition.py)
- **Training.** The [stage runner](stages.py) initializes fresh rank-8 LoRA adapters on query and value projections, with 540,672 trainable parameters. FP16 base weights, FP32 adapters and optimizer state, gradient scaling, four completions per group, temperature 1, cap 192. The SFT sampler disables adapters. GRPO samples on policy. [Checkpoint recovery](recovery.py) restores optimizer, scaler and random states.
- **Grading.** Training answers use CPython-WASI. Linux benchmark workers apply resource limits and seccomp. The training harness shares guest state with the answer and trusts guest output. [Independent credit checks](verify_successes.py) rechecked every credited assertion in a fresh guest. Small test suites can still reward incorrect programs. These adapted local graders limit comparison with official leaderboards.
- **Statistics.** Average seeds within task, subtract the methods and resample the same tasks 10,000 times. The interval conditions on these seeds. Only 24 independent task IDs contribute to the primary comparison. Capped and duplicate samples stay in the denominator. [Per-seed records](study/matched/analysis.json)

## What went wrong in v1 and its pilots

The 128-token training pilot capped 85/128 answers. Raising the cap to 192 produced eight uniform-reward groups and zero updates before the stop rule fired. A concise instruction produced eleven updates in 32 groups, with 55/128 answers still capped. The second half scored lower on different prompts. [Original pilot](logs/local/pilot-verify.json) · [Stopped pilot](logs/local/cap192/summary.json) · [Concise pilot](logs/local/concise/summary.json)

The first SFT run stopped during plotting after a partial final group exposed an averaging mismatch. Correcting the plot check and restoring group 40 reproduced the last two groups and identical adapter bytes. [Run history](STATUS.md)

## Reward quality and runtime

In a separate [single-seed audit](docs/reward-audit.md), the weak treatment widened the first-versus-reserved assertion gap by 3.85 percentage points across 39 paired tasks. Review of 32 flagged answers found no clear exploitation. The treatments changed both example visibility and test count.

[GPU profiling](docs/profile.md) put generation at 82.83% of step time across three successful warm updates (median share). The full step processed a median 131.6 generated tokens/s.

## Distinct baselines and earlier work

- **FP16 calibration.** Greedy decoding solved 92/164 HumanEval+ and 162/378 MBPP+, above the gates of 86 and 147. One canonical HumanEval/32 control missed its original tolerance. [Calibration, thresholds and exceptions](docs/fp16.md)
- **Historical CPU run.** INT8 solved 0/182 dated problems at a 256-token cap. FP16 solved 7/182 at 512 tokens, including 6/45 easy. Hardware, precision, batch and cap changed together. A [12-problem cap check](logs/local/cap-results.json) cannot isolate a precision effect. [LiveCodeBench protocol](docs/livecodebench.md)
- **Earlier arithmetic pilot.** All three methods solved 7/24 on a small public slice with unmatched training budgets. These prompts and scores stay separate from internal validation. [Pilot records](logs/pilot-passk.json) · [Method](docs/protocol.md)

## Project map

| Goal | Start here |
|---|---|
| Reproduce the comparison | [Setup and commands](docs/reproduce.md), [checks](verify_pending.sh), [notebooks](notebooks/) |
| Audit the results | [Plans and raw records](study/matched/comparison.zip), [CPU replay](replay_matched.py), [analysis](matched_report.py) |
| Inspect the reward treatments | [Protocol](docs/reward-audit.md), [implementation](reward_audit.py) |
| Inspect GPU timing | [Measured profile](docs/profile.md), [operator table](study/profile/operators.txt) |
| Understand a training step | [Loss](docs/grpo_explained.md), [profiler](profile_training.py) |
| Prepare for interviews | [Interview questions](docs/interview.md), [pitches](docs/project_pitch.md), [résumé drafts](docs/resume.md) |
| Check remaining limits | [Final audit](FINAL_AUDIT.md), [Scope decisions](SCOPE.md), [status](STATUS.md) |

The [revised scope](SCOPE.md) defers external sampled suites, 1.5B scaling and speedup experiments. The observed results describe one model and training budget. See the [numerical claim ledger](docs/claim-audit.md).

## Sources and attribution

The project implements its own objective, training loop and measurement code. Transformers handles generation and PEFT provides LoRA. [DeepSeekMath](https://arxiv.org/abs/2402.03300) introduces GRPO. [TRL](https://github.com/huggingface/trl/tree/v0.24.0) supplies a fixed-input reference. For pass@k and sampling budgets see [Chen et al.](https://arxiv.org/abs/2107.03374) and [Yue et al.](https://arxiv.org/abs/2504.13837).

[Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) · [Technical report, page 21](https://arxiv.org/pdf/2409.12186#page=21) · [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) · [EvalPlus](https://github.com/evalplus/evalplus) · [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) · [CPython WASI](https://github.com/vmware-labs/webassembly-language-runtimes)

The fenced-code extraction pattern was adapted from [Coding-RL](https://github.com/ziwenx1973/Coding-RL). Its MIT notice is in [LICENSE](LICENSE).
