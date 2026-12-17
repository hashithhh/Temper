# Temper status

**v2 complete.** Training, evaluation and analysis finished. The [report](docs/v2-results.md) includes the amended protocol, calibration comparison and post hoc uncertainty checks. No further training is scheduled.

| Stage | Evidence |
|---|---|
| Training | Six runs reached 245,760 generated tokens each. [Adapter and log hashes](logs/v2/adapter-manifest.sha256) · [Run summaries](study/v2/training.json) |
| Evaluation | All 200 tasks, three arms, three seeds and eight attempts per cell yielded 14,400 graded answers. [Cell counts](study/v2/counts.csv) · [Timing](study/v2/timing.log) |
| Analysis | GRPO − rejection SFT sampled pass@1 was +1.69 pp (paired 95% CI +0.77 to +2.67) conditional on seeds 17, 42 and 91. [Seed checks](study/v2/robustness.log) |
| Release | [Audit](FINAL_AUDIT.md) · [Claim sources](docs/claim-audit.md). Remote publication requires owner approval. |

The laptop stayed in balanced mode when ACPI rejected performance mode. Official grading completed after a transient reference failure. See the report for the run record and limits.

## Earlier work

The [original chronological log](study/v2/prior-status.log) preserves pilot failures, checkpoint recovery and v1 release checks. The [v1 analysis](docs/comparison.md) covers a different task pool. The earlier arithmetic [pilot report](docs/pilot-results.md) remains separate.
