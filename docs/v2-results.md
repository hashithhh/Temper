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
- Protocol commit: `81a38638cba7df4909879d6087c2658e7b783dce`.
- Evaluation code commit: `69d4b31a815b8386537e75d5344b9e5fc6832d72`.
- Final evaluator/grader code commit: `65cec1622b042e0e23dc8e5342eac6db3b503dd0`.
- Reference retry commit: `1cf3dcc2ef45bbed47e3370911cd895fa0e299a6` (up to three retries on reference checks; persistent failures stop evaluation).
- Adapter and training-log manifest commit: `69d4b31a815b8386537e75d5344b9e5fc6832d72`.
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
