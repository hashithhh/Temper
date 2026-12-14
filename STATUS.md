# Temper exit checklist

| Criterion | State | Evidence / next step |
|---|---|---|
| 1 Correctness | done | logs/tests.log, test_temper.py and docs/grpo_explained.md. Fixed-input TRL and gradient tests passed. |
| 2 Data | done | prepare.py, logs/split.json and logs/hashes.log. Filtered 374 training rows to 207 against 550 evaluation prompts. GPU use pending. |
| 3 Evaluation | done (subset) | logs/public.json and logs/rescore.log. Same 7 of 24 solved by each model. Adapted EvalPlus and LiveCodeBench harness. Full suites not run. |
| 4 GPU learning | blocked | GPU not run. notebooks/01_Temper_GPU.ipynb, logs/notebook-test.log. CPU check in logs/preflight/summary.json, one update only. |
| 5 Matched comparison | blocked | not run |
| 6 Curves | blocked | not run |
| 7 Weak reward | blocked | New experiment not run |
| 8 Scale | blocked | not run |
| 9 Efficiency | blocked | CPU only in logs/preflight/step2-profile.txt and metrics.jsonl. GPU and vLLM not run. |
| 10 Release | in progress | Final results not run |

Next: run notebooks/01_Temper_GPU.ipynb on a free T4 and inspect Temper-GPU-results.zip. No downstream runs before trend diagnosis.

Verification: logs/full-tests.log and logs/notebook-test.log. CPU check used the first two prompts from the seeded MBPP ordering. Both were scored before the only update. See logs/verified.json and README.md.

No criteria cut. Results in RESULTS.md refer only to the earlier custom arithmetic pilot.

## Notebook revision — iteration A
Deduplication audit passed. logs/dedup.json reproduces every kept and removed ID from logs/split.json. Primary counts use ID, normalized text, shared function name, trigram Jaccard ≥0.50, repeated train text, test count, then interface. Five similarity-only ties at threshold are listed with both texts. Full calibration and restart tests pending. The 24-problem result is a pilot sanity check, not evidence.
