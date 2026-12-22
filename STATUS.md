# Temper status

**v2 complete.** Training, evaluation and analysis finished. The [report](docs/v2-results.md) includes the amended protocol, calibration comparison and post hoc uncertainty checks. No further training is scheduled.

| Stage | Evidence |
|---|---|
| Training | Six runs reached 245,760 generated tokens each. [Adapter and log hashes](logs/v2/adapter-manifest.sha256) · [Run summaries](study/v2/training.json) |
| Evaluation | All 200 tasks, three arms, three seeds and eight attempts per cell yielded 14,400 graded answers. [Cell counts](study/v2/counts.csv) · [Timing](study/v2/timing.log) |
| Analysis | GRPO − rejection SFT sampled pass@1 was +1.69 pp (paired 95% CI +0.77 to +2.67) conditional on seeds 17, 42 and 91. [Seed checks](study/v2/robustness.log) |
| Release | [Audit](FINAL_AUDIT.md) · [Claim sources](docs/claim-audit.md). Published with owner approval on 2026-12-22. |

The laptop stayed in balanced mode when ACPI rejected performance mode. Official grading completed after a transient reference failure. See the report for the run record and limits.

## Earlier work

The [original chronological log](study/v2/prior-status.log) preserves pilot failures, checkpoint recovery and v1 release checks. The [v1 analysis](docs/comparison.md) covers a different task pool. The earlier arithmetic [pilot report](docs/pilot-results.md) remains separate.

## Documentation review

- **Figure.** The first pass found that the README only illustrated the earlier study. The [new figure](study/v2/results.png) and [CPU replay](study/v2/figure.py) use the saved counts and estimates. All reported arm and paired means and intervals matched.
- **README.** The next pass moved the amended comparison to the first screen and updated the [claim links](docs/claim-audit.md). The documentation and path checks passed.
- **Walkthrough.** The [demo guide](docs/demo.md) distinguishes the completed study from the earlier inconclusive comparison. The [evidence guide](docs/evidence.md) distinguishes the examples in the overlap summary from the full [exclusion record](logs/dedup.json). GPU reruns and fresh grading were outside this review.

## Offline reproducibility

- All 66 baseline tests passed. The [standard-library demo](demo.py) now recomputes v2 first. Its paired Python bootstrap gives +0.75 to +2.65 pp. NumPy's recorded interval is +0.77 to +2.67 pp. The original [v1 tour](analysis/demo_v1.py) still matches the archived output byte for byte.
- [Verification](verify_v2.py) matched all 19 rows with reproducible values. A one-count change, damaged task split and incorrect table entry each failed verification. The released files lack the adapter tensors needed for LoRA-B norms.
- The reorganized code passes all nine archived source-manifest checks. The [CPU workflow](.github/workflows/cpu.yml) includes the v2 verifier, robustness log, figure data and fixed-input TRL parity.
- Local CPU verification passed all 60 retained tests and seven new tests. The 29 fixture checks overlap with that suite. The isolated notebook checks passed 18 tests. The full suite now compares a temporary date selection with the existing cache. The historical FP16 scores and summary, v1 analysis, reward ZIP and both v2 figure files reproduced byte for byte. GitHub Actions and hosted notebooks remain unverified.
