# Temper v2 evaluation amendment · 2026-12-16

The owner approved reducing held-out sampling from 16 to 8 attempts per task after all six training runs completed. The original locked protocol in `comparison-plan-v2.md` remains unchanged and is retained for the audit trail.

The amended evaluation retains all 200 held-out tasks, all three arms (frozen, rejection SFT, GRPO), and seeds 17, 42, and 91. It uses eight generated attempts for each task, arm, and seed, for 14,400 attempts total. Sampling uses the existing deterministic seed formula `10000 × run seed + zero-based task position`. The primary contrast remains GRPO minus rejection SFT at sampled pass@1, paired by task, averaged equally across tasks, with 10,000 paired task-bootstrap draws and a percentile 95% interval conditional on these seeds. Secondary comparisons remain each trained arm versus frozen. pass@4 and pass@8 are descriptive. pass@16 is not estimable under this amendment.

This amendment reduces the attempt budget by half and may widen uncertainty. Results will be described as an owner-approved amended evaluation, not as execution of the original 16-attempt preregistration. It was recorded before evaluation and before held-out answers were generated.
