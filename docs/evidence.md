# Claim ledger

| Defensible statement | Evidence | Boundary |
|---|---|---|
| Fixed-input GRPO loss and gradient parity | [Tests](../test_temper.py), [run](../logs/docs-test.log), [derivation](grpo_explained.md) | No full-trajectory equivalence claim |
| 374 input problems, 207 retained | [Split](../logs/split.json), [audit](dedup.md), [dated overlap](../logs/lcb-overlap.json) | Heuristics cannot guarantee semantic disjointness |
| 1,055 source rows, 182 dated problems, 45 easy | [Manifest](../logs/live-dates.json), [cross-check](../logs/v6-crosscheck.log) | Post-release window, no proven pretraining cutoff |
| INT8 base solved 0/182, including 0/45 easy | [Raw answers](../study/lcb-cpu/), [scores](../study/lcb-cpu/scores.json), [replay](../logs/v6-replay.log), [diagnostics](../logs/v6-verify.json) | One greedy attempt, 256-token limit, custom grader |
| Six correct controls passed and six negative controls failed | [Control log](../logs/v6-controls.log) | Controls are separate from generated results |
| Earlier arithmetic adapters and base each solved 7/24 | [Pilot](../logs/pilot-passk.json) | Pilot sanity check, not evidence of a treatment effect |
| CPU recovery and synthetic tests passed | [Regression log](../logs/v6-regression.log), [test source](../test_workflow.py) | No verification of CUDA recovery or Kaggle VM persistence |
| Greedy FP16 solved 92/164 HumanEval+, 162/378 MBPP+ and 7/182 dated LiveCodeBench | [Gate](../logs/local/prefill.json), [LiveCodeBench](../study/fp16/live/summary.json) | Frozen base only |
| 128-token pilot took nine updates, 192-token replication stopped without updates | [Original pilot](../logs/local/pilot-verify.json), [replication](../logs/local/cap192/verified.json) | The replication stopped at group eight |
| Concise pilot had 11 updates, 24/128 training successes and a verified checkpoint replay | [Summary](../logs/local/concise/summary.json), [verification](../logs/local/concise/verified.json) | Seed 42 only. Pilot task 965 is related to validation task 933 and excluded from all matched training |
| Three-seed comparison in progress | [Locked protocol](comparison-plan.md), [status](../STATUS.md) | No treatment conclusion yet. Profiling pending and scaling deferred |

## How this fits an AI résumé

Crucible demonstrates pretraining and architecture experiments. Bellows demonstrates serving and inference performance. Temper can demonstrate how to decide if a policy update improves coding under a fixed rollout budget. The strongest interview evidence would pair a measured change in success rates with a failure case, uncertainty and exact cost. These are independent projects unless their integration is demonstrated.

**Release decision today** — Use the implementation wording. The measured comparison remains open. A credible null result can support a flagship project once the experiment is complete.
