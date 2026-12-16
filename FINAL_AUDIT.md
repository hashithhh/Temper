# Temper release audit

**Verdict — ready for a private portfolio release under the [revised scope](SCOPE.md).** All twelve active phases have evidence. The original thirteen-phase plan remains incomplete. The experiment supports an inconclusive comparison at a fixed rollout budget. It establishes neither superiority nor equivalence.

## Evidence by phase

| Phase | Check and outcome |
|---|---|
| 00 | [Claim ledger](docs/evidence.md) separates fixtures, reference controls, early pilots and actual generations. [GRPO checks](test_temper.py) compare fixed-input loss and gradients to TRL. No full training-trajectory parity claim. |
| 01 | [CUDA recovery](logs/local/cuda-recovery.log) checked a tiny model and optimizer on the RTX 4050 Laptop. [Pilot verification](logs/local/concise/verified.json) covered real checkpoint replay. Cloud persistence remains untested. |
| 02 | [FP16 calibration](docs/fp16.md) cleared both gates with 92/164 HumanEval+ and 162/378 MBPP+. Dated LiveCodeBench scored 7/182. Precision, prompt and cap changed from the CPU zero, so causal attribution is unavailable. |
| 03 | [Original](logs/local/pilot-verify.json), [stopped](logs/local/cap192/verified.json) and [concise](logs/local/concise/summary.json) pilots took 9, 0 and 11 updates respectively. Real parameter updates do not establish improved generalization. |
| 04 | [Locked comparison](docs/comparison-plan.md) used fresh adapters, seeds 17, 42 and 91, and 24,576 generated tokens per trained run. Six training runs took 50 SFT and 45 GRPO updates in total. Three frozen samples supply controls. Optimized tokens and elapsed time differed. |
| 05 | [Replay and inference](docs/comparison.md) covered 3,456 answers on 24 held-out tasks. GRPO passed 241/1,152 and SFT 251/1,152. The pass@1 difference was −0.87 percentage points (paired 95% interval −2.08 to +0.26). Both reached 51.39% at pass@16. Greedy transfer solved 7/182 for each GRPO seed and 7, 8, 7 for SFT. |
| 06 | [Reward audit](docs/reward-audit.md) paired 39 tasks with one seed. The common gap widened by 3.85 points. The partially blinded assistant review classified 32 flags with no clear exploitation. There was no independent human annotation. |
| 07 | Deferred both 1.5B arms. No scaling or quantization inference. |
| 08 | [GPU profile](docs/profile.md) found generation dominated three warm successful updates. The trace digest was checked locally. Compact timing and operator records ship with the source. |
| 09 | [Linux setup](docs/reproduce.md), [fresh installation](logs/local/ci/fresh-install.log), CPU fixtures, fault tests, notebook validation and archived replay cover reproducibility. GPU runs used the local laptop. |
| 10–11 | [README](README.md), [offline demo](docs/demo.md), [40 questions](docs/interview.md), [pitches](docs/project_pitch.md) and [résumé](docs/resume.md) link claims to measurements. |
| 12 | [Release builder](build_release.py) checks filtered history, archive CRCs, cloned Git objects, file equality, documentation, demo output and independent statistics. Run from the filtered checkout only. |

## Findings by severity

**Critical — resolved.** The early zero and pilots alone could not support a comparison. Calibration, six trained runs, frozen controls and independent [pass@k estimates](study/matched/independent.json) now exist. The original local history contained checkpoint binaries. The private export excludes them and preserves the working repository separately.

**Major — resolved or bounded.** A shortened final group exposed a plot aggregation mismatch in SFT seed 17. The fix, resume and [accounting](docs/comparison.md) preserved the budget. A secondary [partition screen](partition.py) excluded six training problems, leaving 177. Pilot task 965 resembled held-out 933. No pilot adapter entered matched training. Semantic overlap and pretraining exposure cannot be ruled out. The 10,000 paired task resamples condition on three seeds. Only 24 independent problem IDs inform uncertainty.

**Major — grading limits.** Control solutions passed 541 of 542 Plus tasks. HumanEval/32's reference missed the tolerance and the original test remained in scoring. The adapted graders limit leaderboard comparability. Fresh guest checks revalidated credited assertions, but sparse tests can accept incorrect implementations. One order-sensitive middle assertion varied on task 712 without altering reward or the primary contrast. The reward treatments change visibility and assertion count together.

**Minor — reproducibility limits.** The large profiler trace remains local. Trace timings vary. The reward plot is a separate file required for repacking. Reproduction instructions include that copy. Notebook validation does not prove a hosted runtime executed.

## Original exit criteria and reproduction

Criteria 1–5, 7 and 10 have evidence within the local study design. Criteria 6 and 9 are partial against the original plan. External multi-sample pass@k and a controlled optimization benchmark remain deferred. Criterion 8 is deferred in full. There is no measured speedup or external sampled gain. No further hardware run is required for the revised scope.

From the source root run `python3 -I -S demo.py`. With the [documented environment and cached data](docs/reproduce.md), run `bash check_fixtures.sh`, `bash verify_pending.sh` and `python validate_notebook.py`. The clean CPU run passed 13 fixture tests and 66 workflow tests, with overlap between suites. Recomputed comparison statistics and demo output matched saved results. The 433-record reward ZIP was rebuilt byte for byte. Full GPU regeneration requires the pinned weights and datasets. The ZIP and bundle omit those downloads and optimizer state.

To create a new release, run `python build_release.py ../Temper-release` with a fresh target from clean filtered main, then `(cd ../Temper-release && sha256sum -c SHA256SUMS)`. Use START.txt to restore the bundle.

## Résumé entry

**Temper — PyTorch, LoRA, GRPO, CUDA**  
Compared GRPO and rejection-sampling SFT on a 0.5B code model across three seeds and 147,456 generated training tokens on a 6 GB GPU. Evaluated 3,456 held-out completions and measured a −0.87 percentage-point pass@1 difference (paired 95% interval −2.08 to +0.26).

Use this entry only for work you can personally explain and accurately claim. The project records establish experimental outcomes, not individual authorship.
