# Five-minute offline walkthrough

Start in the project root with Python 3.11 or newer. No GPU, model download or generated-code execution is needed.

1. **First minute** — Explain what equal training rollout tokens control and which costs remain unmatched. Show [the current status](../STATUS.md).
2. **Second minute** — Show [the loss](../temper.py#L25) and [its derivation](grpo_explained.md). Explain why detaching old log probabilities makes the ratio one with a nonzero gradient.
3. **Third minute** — Open [the selection](../logs/live-select.log). Explain how using just the last file would miss seven eligible problems. Show [the controls](../logs/v6-controls.log).
4. **Fourth minute** — Run the commands below. The first validates IDs and saved answers against per-problem verdicts and prints the tally. The second checks that the original and replay summaries agree. Neither runs a new benchmark.
5. **Last minute** — Show an actual failed answer in [the saved outputs](../study/lcb-cpu/abc387_a.json). Discuss how a placeholder can fail every test. Explain why changing precision and token budget simultaneously prevents attributing the difference to precision alone. Finish with the FP16 calibration requirement.

```bash
python verify_live_scores.py
python -c "from pathlib import Path; a=Path('logs/v6-scores.log').read_bytes(); b=Path('logs/v6-replay.log').read_bytes(); assert a==b; print('Scoring summaries agree')"
```

The saved run reports zero successes in every difficulty group. A future demo should show new results side by side with this historical run, keeping decoding settings explicit.
