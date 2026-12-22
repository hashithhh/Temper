# Claim ledger

| Defensible statement | Evidence | Boundary |
|---|---|---|
| v2 GRPO minus rejection SFT at sampled pass@1 was +1.69 points (paired 95% CI +0.77 to +2.67) | [Counts](../study/v2/counts.csv), [replay](../study/v2/figure.py), [results](v2-results.md) | 200 held-out MBPP+ tasks, three fixed seeds, [eight attempts](v2-amendment-2026-12-16.md) |
| v2 matched 245,760 generated tokens per trained arm and seed | [Run summaries](../study/v2/training.json), [plan](comparison-plan-v2.md) | Update counts differed |
| Fixed-input GRPO loss and gradient parity | [Tests](../tests/test_temper.py), [run](../logs/docs-test.log), [derivation](grpo_explained.md) | No full-trajectory equivalence claim |
| 374 input problems, 207 retained | [Split](../logs/split.json), [audit](dedup.md), [dated overlap](../logs/lcb-overlap.json) | Heuristics cannot guarantee semantic disjointness |
| 1,055 source rows, 182 dated problems, 45 easy | [Manifest](../logs/live-dates.json), [cross-check](../logs/v6-crosscheck.log) | Post-release window, no proven pretraining cutoff |
| INT8 base solved 0/182, including 0/45 easy | [Raw answers](../study/lcb-cpu/), [scores](../study/lcb-cpu/scores.json), [replay](../logs/v6-replay.log), [diagnostics](../logs/v6-verify.json) | One greedy attempt, 256-token limit, custom grader |
| Six correct controls passed and six negative controls failed | [Control log](../logs/v6-controls.log) | Controls are separate from generated results |
| Earlier arithmetic adapters and base each solved 7/24 | [Pilot](../logs/pilot-passk.json) | Pilot sanity check, not evidence of a treatment effect |
| CPU recovery and synthetic tests passed | [Regression log](../logs/v6-regression.log), [test source](../tests/test_workflow.py) | [CUDA recovery](../logs/local/cuda-recovery.log) checked separately. Kaggle VM persistence untested |
| Greedy FP16 solved 92/164 HumanEval+, 162/378 MBPP+ and 7/182 dated LiveCodeBench | [Gate](../logs/local/prefill.json), [LiveCodeBench](../study/fp16/live/summary.json) | Frozen base only |
| 128-token pilot took nine updates, 192-token replication stopped without updates | [Original pilot](../logs/local/pilot-verify.json), [replication](../logs/local/cap192/verified.json) | The replication stopped at group eight |
| Concise pilot had 11 updates, 24/128 training successes and a verified checkpoint replay | [Summary](../logs/local/concise/summary.json), [verification](../logs/local/concise/verified.json) | Seed 42 only. Pilot task 965 is related to validation task 933 and excluded from all matched training |
| v1 GRPO 20.92%, SFT 21.79%, difference −0.87 pp (95% interval −2.08 to +0.26) | [3,456 sampled answers](../study/matched/comparison.zip), [independent check](../study/matched/independent.json) | 24 internal tasks, conditional on three seeds |
| Both v1 trained arms reached 51.39% at pass@16 | [Per-seed and paired results](../study/matched/analysis.json) | Equal observed coverage cannot establish equivalence |
| All six v1 runs generated 24,576 training tokens each | [Accounting](comparison.md), [replay ledger](../study/matched/replay-service.log) | Different optimized tokens and GPU time |
| 39 paired reward tasks | [Review](reward-audit.md), [estimates](../study/reward/gaps.json) | One seed and two simultaneous treatment changes |
| 82.83% median generation share | [Profile](profile.md), [measurements](../study/profile/measurements.json) | Three successful warm steps |

## Interpretation

The [v2 comparison](v2-results.md) favors GRPO at sampled pass@1. Its lead narrows at pass@8. The [v1 comparison](comparison.md) was inconclusive on a different task pool. Keep per-seed differences and task-level uncertainty alongside the means.

## Reading the screens and pilots

The [training screen](../prepare.py) compared 374 rows to HumanEval+, MBPP+ and eight historical AtCoder prompts. Six exclusions based on similarity alone landed exactly at the inclusive 0.50 word-trigram threshold. The [examples](dedup.md) show five cases. The [ledger](../logs/dedup.json) retains all decisions. Different wording can conceal the same algorithm. After the internal holdout and six further exclusions, 177 training tasks remained. The [locked v2 selection](comparison-plan-v2.md) excluded eight prior pilot IDs and ranked the rest independently of scores.

In the [128-token pilot](../logs/local/pilot-metrics.jsonl), 44 of 85 capped answers failed syntax checks, compared with one of 43 shorter answers. Six capped answers still passed. Raising the cap alone to 192 left all eight initial groups uniform and triggered the stop rule. Changing only the system instruction then produced 11 mixed groups. Of 55 capped [concise answers](../logs/local/concise/metrics.jsonl), 36 opened a fence without closing it, 23 failed syntax checks, 28 failed tests and four passed. The halves used different tasks, so a drop in reward cannot isolate a policy change.
