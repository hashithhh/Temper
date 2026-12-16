# Temper v2 comparison

**Locked 2026-12-16, before v2 training or evaluation.** This is a prospective protocol. The [v1 comparison](comparison-plan.md) remains the published result.

## Training

Train rejection SFT and GRPO for exactly 245,760 generated tokens each (10× v1) at each of seeds 17, 42 and 91. Frozen has zero updates and the same three sampling seeds. Start each trained run from pinned Qwen2.5-Coder-0.5B-Instruct FP16 with fresh rank-8 q/v LoRA adapters, zero B and empty AdamW state. Cycle the same seeded ordering of 177 training tasks. Keep the v1 objectives and hyperparameters, including learning rate 0.00005, beta 0.04, group size four, concise prompt, temperature 1, unrestricted sampling and 192-token cap. SFT samples from frozen and fits verified passes. GRPO updates on mixed groups. Keep v1 stop-token accounting, shortened final groups and skipped partial updates. Document and justify any change in a dated amendment before running it.

## Held-out pool

Use 200 of 378 pinned MBPP+ tasks. In the matched study MBPP+ was used only for base-model calibration, never for selection. Exclude the eight IDs also seen in the [older public pilot](../study/scores.json). Apply [dedup.py](../dedup.py) against the training pool by ID, normalized prompt, function name and word-trigram Jaccard ≥ 0.50. No MBPP+ IDs overlap because [prepare.py](../prepare.py) screened training against the full suite. The [training exclusion ledger](../logs/dedup.json) records IDs and reasons. The [v1 partition](../partition.py) also reserves 24 tasks and removes training IDs 713, 840, 864, 880, 892 and 965 for internal overlap.

Rank remaining IDs by ascending SHA-256 of the UTF-8 string `Temper-v2/Mbpp/N`, where N is the decimal ID. Take the first 200 in that order, without looking at scores. The [locked manifest](v2-pool.json) lists every included ID and all exclusions by reason. No task replacement.

## Analysis and stopping

Finish all six training budgets before sampling. Draw 16 attempts together per task and arm with seed 10000 × run seed + zero-based task position. Supply the MBPP+ prompt and entry point only. Use the isolated EvalPlus grader on base and plus tests. Retain duplicates and capped answers. Count extraction failures, wrong answers and candidate timeouts as failures.

Primary contrast is GRPO − rejection SFT at sampled pass@1 (passes / 16). Average paired differences across seeds within task, then average tasks equally. Use 10,000 paired task bootstrap draws with replacement, seed 42, reporting the percentile 95% interval conditional on these seeds. An interval containing zero is a null result (inconclusive, no equivalence claim). An interval wholly above zero favors GRPO and wholly below favors SFT. Report each trained arm vs frozen at pass@1 with the same rule as secondary checks for movement. Report per-seed differences and descriptive pass@4, 8 and 16. Secondary findings cannot override the primary. The larger design targets improved precision without guaranteeing power for any particular effect.

Stop after 28,800 attempts. No interim decisions, extra seeds, budget extensions or best-checkpoint selection. Halt on calibration, split, accounting, sandbox or recovery failure, nonfinite state, no updates or flat group reward totals, or resource failure. Preserve failures and resume only from consistent checkpoints with identical settings. An incomplete matrix is blocked, never a null result.

## Operation

In the [prepared Linux environment](reproduce.md), use `bash run_v2.sh --dry-run` for synthetic CPU fixtures. For the later run use `bash run_v2.sh --run ../runs/pilot-concise/Temper-results.zip` from clean main. Repeat the same command after interruption. Keep the local checkpoints and logs in `logs/v2/`.
