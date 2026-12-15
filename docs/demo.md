# Five-minute offline walkthrough

Use Python 3.11 or newer from the project root. The demo reads bundled records without network access, model weights, third-party libraries or execution of generated answers.

```bash
python3 -I -S demo.py
```

**Minute 1 · Question.** Open the [locked plan](comparison-plan.md). Explain why a generated-token budget lets both trainers spend the same rollout allowance. SFT throws away failed responses. GRPO uses both successes and failures in mixed groups. Optimization work and total device time can differ.

**Minute 2 · Calibration.** Point to 92/164 and 162/378, above the prespecified gates of 86 and 147. Read the [known control exception](fp16.md). These are scores of the untrained checkpoint. The demo recounts saved verdicts. It cannot rerun sandbox tests without data.

**Minute 3 · Failure.** Show the [CPU answer](../study/lcb-cpu/abc399_a.json) and the [FP16 answer](../study/fp16/live/abc399_a.json) for the same problem. Contrast 0/182 and 7/182. Precision, hardware, batch size and token cap changed together. Show the [12-task diagnostic](../logs/local/cap-results.json) and explain its limited coverage.

**Minute 4 · Learning.** Use [the objective](../temper.py#L25) and [derivation](grpo_explained.md). At a fresh update the detached probability ratio is one and its gradient can still be nonzero. The 192-token original-prompt run stopped at eight groups. All four answers agreed on reward within every group, leaving zero relative advantages. The concise run made eleven updates, with 55/128 answers still capped. Discuss why improved training reward cannot settle generalization.

**Minute 5 · Decision.** If the snapshot contains the verified comparison, read the GRPO minus SFT difference at pass@1 and pass@16. An interval spanning zero leaves the direction uncertain. The interval resamples 24 tasks and conditions on three seeds. If the comparison is unavailable, say so and end with the [latest verification status](../STATUS.md). Never use a pilot to fill a missing result.
