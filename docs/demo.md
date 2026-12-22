# Five-minute offline walkthrough of Temper v2

With equal generated training tokens, GRPO led rejection SFT by **+1.69 percentage points at sampled pass@1** (paired 95% CI +0.77 to +2.67). Open the [figure](../study/v2/results.png) and [report](v2-results.md). From the repository root, run this with Python and NumPy.

```bash
python3 -I -S demo.py
python verify_v2.py
python study/v2/figure.py --check
```

The demo needs only Python. Its paired task interval uses Python’s random generator and appears alongside the recorded NumPy interval. The verifier reproduces the recorded draws and checks the tables. The figure check reads [counts](../study/v2/counts.csv) and [saved estimates](../study/v2/comparison.json) offline. It requires no model, GPU or dataset. It cannot independently verify the underlying grades.

## Minute 1 · Count the passes

Read the three totals. Frozen passed 1,548 of 4,800 answers (32.25%), rejection SFT passed 1,577 (32.85%) and GRPO passed 1,658 (34.54%). Each arm covers 200 held-out MBPP+ tasks, three fixed seeds and eight attempts. Sampled pass@1 uses all eight answers to estimate the chance that one random draw passes.

## Minute 2 · Follow a training answer

Open the [sampler and update](../training/stages.py#L211). The [training sandbox](../src/wasm_runner.py) runs assertions on each answer. Rejection SFT fits passing answers from the frozen model. GRPO compares answers from the current policy within the same prompt. When every reward agrees, GRPO skips the update. Show the [six runs](../study/v2/training.json). Each generated 245,760 tokens, but the update counts differ.

## Minute 3 · Show what changed

Compare the [locked plan](comparison-plan-v2.md) with the [2026-12-16 amendment](v2-amendment-2026-12-16.md). After training and before evaluation, the team cut attempts from 16 to 8 per task, arm and seed. All tasks and seeds remained. The [timing record](v2-results.md#amendment-timing) documents the sequence. The [isolated grader](../evaluation/judge.py) checked 14,400 answers. There are too few attempts to estimate pass@16.

## Minute 4 · Read the intervals

Find the zero line. GRPO minus rejection SFT is +1.69 points (+0.77 to +2.67). GRPO minus frozen is +2.29 (+1.38 to +3.23). Rejection SFT minus frozen is +0.60 (−0.38 to +1.58). That last interval includes zero. The [replay](../study/v2/figure.py) averages the paired differences over seeds within each task, then resamples tasks 10,000 times. The intervals condition on seeds 17, 42 and 91.

## Minute 5 · Explain the smaller gap

At pass@8, GRPO solved 361 of 600 task-seed pairs and rejection SFT solved 356. The difference is 5 / 600 × 100, or +0.83 points rounded to two decimals. More attempts narrowed the gap. The evidence covers one 0.5B model and one benchmark family. It cannot tell us whether the model learned new solution strategies.

For context, [v1 was inconclusive](comparison.md). The separate `python3 -I -S analysis/demo_v1.py` command replays the earlier calibration, pilots and v1 comparison.
