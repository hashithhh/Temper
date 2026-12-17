# Temper • revised placement study

Under equal generated training tokens, how does GRPO compare with rejection-sampling SFT on Qwen2.5-Coder-0.5B-Instruct? Measure first-attempt correctness and whether the difference changes with more attempts. A negative, mixed or inconclusive result is a valid outcome.

This plan governs the core release. Keep the original numbered prompts as the technical specification except for the changes below. Use the local RTX 4050 6 GB or free compute. Keep the repository private. The [status ledger](STATUS.md) separates measured results from plans.

The [locked v2 protocol](docs/comparison-plan-v2.md) governs the completed follow-up. The [amendment](docs/v2-amendment-2026-12-16.md) preceded sampling. See the [v2 results](docs/v2-results.md). The table below describes v1.

| Phase | Original requirement | Core release decision |
|---|---|---|
| 00–02 | Audit, hardware, full FP16 calibration | Keep. Preserve controls, base scores and replay evidence. Revalidate before reuse. |
| 03 | Verified learning, recovery and diagnosis | Keep. Investigate the 85/128 capped answers using training records. Lock one change before a fresh pilot and retain both runs. |
| 04 | Frozen base, rejection SFT and GRPO across three seeds | Keep all arms and seeds 17, 42 and 91. Use fresh adapters and identical eligible splits. |
| 05 | Sample all three external suites if feasible | Run sampled pass@k on the fixed 24 internal held-out tasks. Run greedy transfer on all 182 dated LiveCodeBench tasks. Keep HumanEval+ and MBPP+ as base calibration only. Defer external multi-sample evaluation. |
| 06 | Matched reward stress test | Keep both treatments, independent assertion, duplicate checks, manual review, gaps and examples when available. Disclose the visibility and test-count confound. |
| 07 | 1.5B quantized base and trained comparison | Defer both. No claim about model size or quantization effects. |
| 08 | Profile and benchmark an optimization | Keep CPU/CUDA profiling, timing, throughput, peak memory and bottleneck analysis. Defer optimization and speedup claims. |
| 09–12 | Clean reproduction, README, placement materials and final audit | Keep all, including CI fixtures, recovery tests, plots, 40 interview questions, pitch, résumé, offline demo and verified release archive. |

## Compute and measurement rules

- After diagnosis, require genuine mixed groups, verified parameter updates, working recovery and explained truncation before comparison. Stop on flat learning or invalid scoring. Do not use held-out outcomes to choose pilot settings.
- The [locked budget](docs/comparison-plan.md) is 24,576 generated tokens per trained arm per seed, or 147,456 across six training runs. Match actual tokens including EOS and excluding padding. Report optimized tokens, discarded tails, updates and GPU time separately.
- Lock task IDs, sample seeds, decoding and exclusions before comparison. The primary contrast is GRPO minus rejection SFT at sampled pass@1. Secondary outcomes are pass@4, pass@8 and pass@16. Collect 16 attempts per task, arm and seed. Average seeds within task and bootstrap the same problem IDs across arms for paired 95% intervals. Report each seed and the frozen baseline. Show solved and regressed tasks.
- Sampling all 724 external tasks across three arms and three seeds at 16 attempts would require 104,256 attempts. The internal design requires 3,456. These totals exclude training, reward audits and greedy evaluation. The smaller study limits precision and cannot establish external pass@k. This decision precedes post-training outcomes. Prior greedy baseline scores are already known.
- Report greedy LiveCodeBench separately, including all difficulties and the easy subset. Keep final tests out of selection. The low base solve count limits sensitivity. A difference on internal validation alone cannot establish broader transfer.

## Release decision

Work in numbered order, skipping deferred work. At phase 12 audit all original requirements, explicitly listing deferrals, failures and unmeasured outcomes. A core release requires verified training, all matched runs, paired uncertainty, greedy transfer, reward audit, profiling, reproducibility and the placement package. A missing comparison blocks the release. Report readiness for this scope separately from completion of the original plan. Do not infer a speedup, scaling trend or external sampled gain. Revisit optional work only after the core audit.
