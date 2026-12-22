# Temper v2 results

GRPO minus rejection SFT sampled pass@1 was +1.69 percentage points (95% CI +0.77 to +2.67), favors GRPO.

This is the owner-approved amended evaluation. The locked protocol specified 16 attempts. The dated amendment reduced sampling to eight attempts per task after all six training runs finished and before evaluation. We retained all 200 tasks, three arms, and seeds 17, 42, and 91. The original plan was not edited.

## Results

| Arm | pass@1 | pass@4 | pass@8 |
|---|---:|---:|---:|
| Frozen | 32.25% | 51.81% | 59.17% |
| Rejection SFT | 32.85% | 52.59% | 59.33% |
| GRPO | 34.54% | 53.91% | 60.17% |

Primary paired contrast, GRPO − rejection SFT, sampled pass@1

- Mean difference: +1.69 percentage points.
- Paired task bootstrap 95% CI: +0.77 to +2.67 percentage points, 10,000 draws, seed 42.
- Interpretation: favors GRPO. The interval is conditional on the three fixed seeds.

Secondary trained-arm contrasts against frozen, using the same paired task bootstrap

| Contrast | pass@1 difference | 95% CI | pass@4 difference | pass@8 difference |
|---|---:|---:|---:|---:|
| grpo-base | +2.29 pp | +1.38 to +3.23 pp | +2.10 pp | +1.00 pp |
| sft-base | +0.60 pp | -0.38 to +1.58 pp | +0.77 pp | +0.17 pp |

## Provenance and run record

- Tasks: 200 held-out IDs from `docs/v2-pool.json`.
- Attempts: 200 × 3 arms × 3 seeds × 8 = 14,400.
- Seeds: 17, 42, 91. Temperature 1.0. Maximum generation 192 tokens.
- pass@16 is not estimable under the amendment.
- Primary pass@1 differences by seed (GRPO − SFT): 17 +2.00 pp, 42 +1.25 pp, 91 +1.81 pp.
- Training adapter and night-one log hashes: `logs/v2/adapter-manifest.sha256`.
- Amendment: `docs/v2-amendment-2026-12-16.md`.
- Protocol commit: `1cb6b8aae8c01e4e40d69fe57d2b5ea6e5adbf8a`.
- Evaluation code commit: `279321e3d55946f29c4746fec4a13571f1134d55`.
- Final evaluator/grader code commit: `92ba3859b1b55e50ef9ec6878cccf25130cc9fa4`.
- Reference retry commit: `1582fe4e46f97e5eb6891c80c64a85d673af3d3c` (up to three retries on reference checks; persistent failures stop evaluation).
- Adapter and training-log manifest commit: `279321e3d55946f29c4746fec4a13571f1134d55`.
- GPU time: approximately 6.02 GPU-hours from one-minute health samples.
- Maximum recorded GPU temperature: 59 °C.
- Thermal slowdown flags: 8 one-minute samples across training and evaluation. Sampling is intermittent, so this is an approximate bound.

Training runs

| Arm | Seed | Generated tokens | Updates | LoRA-B delta norm |
|---|---:|---:|---:|---:|
| sft | 17 | 245,760 | 146 | 0.2741 |
| sft | 42 | 245,760 | 141 | 0.2652 |
| sft | 91 | 245,760 | 158 | 0.2940 |
| grpo | 17 | 245,760 | 128 | 0.2658 |
| grpo | 42 | 245,760 | 120 | 0.2566 |
| grpo | 91 | 245,760 | 127 | 0.2720 |

## Deviations and stop rules

The owner-approved amendment reduced attempts from 16 to 8 before any held-out answers were generated. The original comparison plan remains unchanged. The laptop stayed in balanced power mode because its Acer ACPI interface rejected performance mode; the owner explicitly authorized proceeding. The official reference checks and complete isolated grading pass succeeded after a transient pre-grading reference failure. All six runs met the full token budget, had at least one update and non-flat group reward totals, and had finite losses. No OOM or traceback occurred.

## Limits

Eight attempts reduce precision relative to the locked 16-attempt design. The confidence interval measures task-sampling uncertainty conditional on these seeds. Secondary results do not override the primary contrast.

## Robustness (post hoc)

All three seeds favored GRPO. Differences below are sampled pass@1 percentage points. The extra precision shows the exact seed fractions before rounding.

| Seed | GRPO − rejection SFT | GRPO − frozen |
|---|---:|---:|
| 17 | +2.0000 | +2.6250 |
| 42 | +1.2500 | +1.1875 |
| 91 | +1.8125 | +3.0625 |
| Hierarchical 95% CI | +0.54 to +2.85 | +1.15 to +3.48 |
| Crossed 95% CI | +0.50 to +2.98 | +0.79 to +3.81 |

The hierarchical bootstrap sampled 200 tasks with replacement and then three paired seeds with replacement independently within each sampled task. Since each training seed actually spans all tasks, the crossed check drew one common set of three seeds per replicate. Both procedures kept the arms paired, used 10,000 draws with NumPy default_rng seed 42 and took percentile endpoints. Both intervals exclude zero for both contrasts. Three observed seeds give limited information about unseen training runs. The registered task-only interval remains primary.

[Cell counts and source digests](../study/v2/counts.csv) come from the locked task order and the local answers and scores for each arm and seed. A status of zero counts as a pass. Run `python study/v2/robustness.py` to reproduce the [output](../study/v2/robustness.log).

### Amendment timing

Commit `279321e3d55946f29c4746fec4a13571f1134d55` recorded the amendment on 2026-12-16 at 23:11:09 IST. Local creation times on the same date were 23:11:23.675 for the evaluation GPU log, 23:11:31.364 for the evaluation lock and 23:11:37.964 for the first held-out answer. The [timing record](../study/v2/timing.log) uses filesystem metadata for untracked files. Those times support the sequence but lack independent Git timestamps. Synthetic fixtures are excluded.

This public copy leaves out private preparation notes, which changed the commit IDs. Dates and code are unchanged. The timing record keeps the original ID, `69d4b31`, which is `279321e` here.

## Base calibration

The [gate](../src/gate.py) subtracted five percentage points from 43.7%, giving 38.7% or at least 147 passes. The [local calibration](fp16.md) used one greedy prefilled completion per task, up to 1,024 tokens, across all 378 MBPP+ tasks. It passed with 162/378 (42.86%). The v2 frozen score of 32.25% is 1,548 passes in 4,800 sampled attempts on the selected 200 tasks, at temperature 1 and a 192-token limit. The prompt, selection, decoding and length budget changed together. This comparison cannot isolate their individual effects or establish a regression.

| Arm | Answers using all 192 tokens | Fraction | No stop token |
|---|---:|---:|---:|
| Frozen | 1,014/4,800 | 21.13% | 1,002 |
| Rejection SFT | 464/4,800 | 9.67% | 461 |
| GRPO | 676/4,800 | 14.08% | 671 |

[Sampling](../training/stages.py) counts a stop token at the final position toward length. The narrower truncation flag requires no stop token. All attempts remain in the denominator.

## Limitations and interpretation

Frozen and GRPO hit the cap on more than 10% of answers. Length constraints could affect arms differently. The effect is modest and restricted to this model size, benchmark family and seed set. GRPO’s lead over SFT narrows from 1.69 points at pass@1 to 0.83 points at pass@8 using unrounded scores. This pattern is consistent with shifting probability toward existing solutions. The study cannot establish whether new strategies emerged.
