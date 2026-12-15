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
| GPU scores, learning, matched comparisons, scaling and profiling | [Current status](../STATUS.md) | Not run in this snapshot |

## How this fits an AI résumé

Crucible demonstrates pretraining and architecture experiments. Bellows demonstrates serving and inference performance. Temper can demonstrate how to decide if a policy update improves coding under a fixed rollout budget. The strongest interview evidence would pair a measured change in success rates with a failure case, uncertainty and exact cost. These are independent projects unless their integration is demonstrated.

**Release decision today** — Use the implementation wording. The measured comparison remains open. A credible null result can support a flagship project once the experiment is complete.
