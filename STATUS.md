# Temper exit checklist

| Criterion | State | Evidence / next step |
|---|---|---|
| 1 Correctness | done | logs/tests.log, test_temper.py and docs/grpo_explained.md. Fixed-input TRL and gradient tests passed. |
| 2 Data | done | prepare.py, logs/split.json and logs/hashes.log. Filtered 374 training rows to 207 against 550 evaluation prompts. GPU use pending. |
| 3 Evaluation | done (subset) | logs/public.json and logs/rescore.log. Same 7 of 24 solved by each model. Adapted EvalPlus and LiveCodeBench harness. Full suites not run. |
| 4 GPU learning | blocked | GPU not run |
| 5 Matched comparison | blocked | not run |
| 6 Curves | blocked | not run |
| 7 Weak reward | blocked | New experiment not run |
| 8 Scale | blocked | not run |
| 9 Efficiency | blocked | not run |
| 10 Release | in progress | Final results not run |

Next: package first GPU learning run.
