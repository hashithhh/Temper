# Temper exit checklist

| Criterion | State | Evidence / next step |
|---|---|---|
| 1 Correctness | done | logs/tests.log, test_temper.py and docs/grpo_explained.md. Fixed-input TRL loss and gradient checks pass. |
| 2 Data | done | logs/split.json, logs/dedup.json, logs/oracles.jsonl and logs/live-dates.json replayed. |
| 3 Evaluation | verified | FP16 base 92/164 HumanEval+, 162/378 MBPP+, 7/182 dated LiveCodeBench. See docs/fp16.md and study/fp16/. |
| 4 GPU learning | pilot and diagnosis complete | Three pilots, including a stopped run. The concise pilot produced 11 updates and 55/128 truncations. See logs/local/concise. No generalization result. |
| 5 Matched comparison | verified | Six matched training runs plus three base samples, all replayed. See docs/comparison.md. |
| 6 Pass at k | verified for revised scope | 3,456 sampled answers and greedy transfer replayed. External pass@k deferred. |
| 7 Reward shortcuts | verified with assisted review | Both treatments replayed. See docs/reward-audit.md. |
| 8 Scale | deferred | Both 1.5B arms are outside the core release. |
| 9 Efficiency | verified for revised scope | See docs/profile.md. Optimization deferred. |
| 10 Release | audited | See FINAL_AUDIT.md, START_HERE.md and docs/interview.md. |

Revised core complete. Start with FINAL_AUDIT.md for the verdict and remaining limits. Earlier entries record the state at each iteration.

Verification: logs/full-tests.log and logs/validation.log. CPU check used the first two prompts from the seeded MBPP ordering. Both were scored before the only update. See logs/verified.json and README.md.

See [the revised scope](SCOPE.md) for deferred work. Results in [the pilot report](docs/pilot-results.md) refer only to the earlier custom arithmetic pilot.

## Notebook revision — iteration A
Deduplication audit passed. logs/dedup.json reproduces every kept and removed ID from logs/split.json. Primary counts use ID, normalized text, shared function name, trigram Jaccard ≥0.50, repeated train text, test count, then interface. Five similarity-only ties at threshold are listed with both texts. Full calibration and restart tests pending. The 24-problem result is a pilot sanity check, not evidence.

## Notebook revision — iteration B
Calibration is blocked on the free GPU run. See logs/prompt-smoke.log for CUDA detection and a truncated CPU prompt check. The initial CPU batch was interrupted before a full score was available. Full model scores are not run. No new GRPO run started.

The first code cell uses the pinned Instruct checkpoint without adapters. Both pass@1 scores must be within five percentage points of, or above, the [reported values](https://arxiv.org/pdf/2409.12186#page=21). See gate.py and logs/validation.log for boundary, partial-suite, wrong-answer, sandbox and stale-gate tests. A failed first suite triggers a complete direct-chat retry. A second miss leaves training blocked. Scores, raw completions, extraction failures, possible missing imports and truncation flags are retained separately.

logs/controls.log records the initial control failures. Adapter changes include list conversion for an empty test dictionary, larger bounded memory for combination lists and longer CPU limits for expensive reference calls. See logs/large-control.log and logs/slow-controls.log. The reference polynomial solver itself violates the residual tolerance on HumanEval/32. The task remains in the suite with its original oracle and tolerance. Linux seccomp blocks new file and network access. EvalPlus runs inside the worker with custom resource limits and its original special oracles. This differs from the stock CLI.

## Notebook revision — iteration C
CPU validation passed. logs/final-reference.log and the separate Mbpp/599 run in logs/slow-controls.log cover 542 unique task IDs. 541 canonical solutions passed. HumanEval/32 produced residual −0.0023150274059275944 against tolerance 0.0001. These are reference controls, not model scores.

logs/validation.log records 3 isolated calibration tests and 12 workflow, objective and data tests. The synthetic CPU fixture in test_workflow.py restores group 4, compares LoRA parameters, optimizer moments, scaler, RNG state and metrics, and checks the plot. logs/background.log verifies a simulated calibration failure still produced the archive and skipped training. No live Kaggle run or CUDA recovery test yet.

The notebook saves complete snapshots every four groups, at flat stop and at completion. Recovery requires an intact output folder. Full GPU calibration, FP16 training, measured VRAM and background platform validation are blocked pending the free T4 run. Upload Temper-results.zip even if calibration blocks training. The original subset remains a pilot sanity check, not evidence.

## Pending-run iteration D — ingestion
CPU test passed in logs/ingest-test.log. Run python ingest.py Temper-results.zip from this directory. It validates completed calibration records, recomputes scores, checks optional training history and checkpoint files, writes imported/ plots and regenerates the current sections of both Markdown files. A synthetic archive and corrupt variants were tested in a temporary folder. No real archive imported. GPU results not run.

## Pending-run iteration E — pilot analysis
python passk.py reproduces logs/pilot-passk.json and checks every solved ID against logs/public.json. Pilot sanity check, not evidence. Each model scored 7/24 on the same tasks. Problem-bootstrap 95% interval 12.5%–50.0%. One greedy answer per task makes higher k unavailable, marked not run. See logs/passk-test.log for hand-calculated tests.

## Pending-run iteration F — comparison
notebooks/03_Compare.ipynb and stages.py are ready for gated execution. logs/compare-test.log verifies the split, budgets, embedded files, failed gate and synthetic CPU gradient steps. Three seeds and equal training-token budgets are configured. Validation is on an internal held-out MBPP split. GPU comparison not run.

## Pending-run iteration G — reward audit
notebooks/04_Reward_Audit.ipynb compares visible and hidden rewards while keeping the last assertion separate in both arms. logs/hack-test.log verifies a controlled false positive in WASI. The audit records suspected outputs without ascribing intent. Real gaps and examples not run.

## Pending-run iteration H — scaling
notebooks/05_Scale.ipynb selects a trained arm from the matched comparison. A full-length allocation and backward probe precedes optimization. Memory failures write aborted.json. Selection, ties, mismatched evidence and headroom checks passed on CPU in logs/scale-test.log. NF4 execution, VRAM and scaled results not run.

## Pending-run iteration I — profiling
notebooks/06_Profile.ipynb records the first successful mixed-group update and logs skipped groups for restart. Wall timing separates rollout, scoring and update. logs/profile-test.log verifies arithmetic and a CPU profiler event. Real GPU throughput, time shares and peak memory not run.

## Pending-run iteration J — dated evaluation
The exact training cutoff is unverified. The [technical report](https://arxiv.org/pdf/2409.12186) describes an evaluation window. The [release announcement](https://qwenlm.github.io/blog/qwen2.5-coder-family/) establishes public availability. logs/checkpoint-dates.json contains the pinned revision metadata and source URLs. As a stricter proxy, require a contest date after the later revision date, 2025-01-12. logs/live-dates.json retains four tasks from January 18 and 25 and excludes four earlier tasks. python live_dates.py creates logs/live-prompts.jsonl for future use. The old public_run.py replay remains frozen for historical reproducibility. Boundary and manifest tests passed in logs/dates-test.log. New LiveCodeBench scores not run.

## Pending-run iteration K — GRPO guide
docs/grpo_explained.md covers the likelihood shift, group baseline, normalization, clipping, KL, masking and gradient accumulation with implementation references and ten interview answers. logs/docs-test.log records the line checks and fixed-input tests against TRL.

## Pending-run iteration L — integration
bash verify_pending.sh passed 31 CPU tests across two isolated interpreters in logs/pending-tests.log. Synthetic calibration and training histories regenerated both plots in a temporary directory. Corrupted summaries and missing checkpoint state were rejected. Pilot scores and date selections reproduced exactly. All four standalone stage notebooks passed embedded-source and syntax checks. Actual Kaggle calibration status is unknown. No GPU work was started here. Full FP16 calibration, stage execution, hardware recovery and performance measurements remain not run.

## Iteration M — corrected LiveCodeBench population
This supersedes the date filter in iteration J. The earlier selector inherited an eight-task January pilot before filtering again. The new loader hashes and scans all six release_v6 files. logs/v6-hashes.log and logs/live-dates.json show 1,055 source rows and 182 retained from 2025-01-01 inclusive. The fifth file contributes seven, the sixth contributes 175. The retained set contains 45 easy, 55 medium and 82 hard questions. The audit against 207 screened training rows found no matching function name or word trigram Jaccard ≥0.50 (logs/lcb-overlap.json). The earlier pilot stays frozen. Score generation is in progress.

## Iteration N — notebook and laptop integration
Notebooks 02 through 06 now validate the same dated cohort. Model evaluation runs in 02 through 05, outside the measured profiling step in 06. logs/v6-crosscheck.log records the independent release check. logs/v6-cases.log covers 4,472 standard-input and 2,807 functional tests. logs/v6-controls.log verifies six positive and six negative controls. logs/v6-regression.log records 37 passing CPU tests across two interpreters. See docs/livecodebench.md for source dates and exact commands.

The native launcher writes answers only. pack_laptop.py builds the prompt bundle and import_laptop.py checks returned files before isolated scoring. The local CUDA preflight failed closed on this CPU-only host. Actual laptop CUDA generation, GPU calibration and further training are not run here.

## Iteration O — full CPU evaluation completed
The 0.5B dynamic INT8 CPU run completed all 182 tasks. study/lcb-cpu/ contains raw answers, extracted programs, plan and verdicts. logs/lcb-cpu.log covers seven completed batches across the restart. Full 0/182, easy 0/45, medium 0/55, hard 0/82. logs/v6-scores.log and logs/v6-replay.log agree. python verify_live_scores.py reproduces logs/v6-verify.json from the dated manifest and raw outputs. No answer was dropped. Six known-correct programs passed in the separate control run. Logs also show truncation and interface problems. The CPU result cannot validate the FP16 training pipeline.

The updated notebook source and tests passed in logs/v6-notebook.log. Use Temper-Laptop.zip on a CUDA computer and return Temper-GPU-answers.zip for scoring. No laptop connection was available from this workspace. GPU calibration and post-training are not run.

## Codex handoff — calibration first

[Open the start guide](START_HERE.md) and [master prompt](prompts/MASTER.md). A clean export of 045b0fa passed the 37 CPU regression tests, notebook checks and saved tally replay with the existing Python environment and verified sibling datasets. See logs/handoff-cpu.log. This verifies a clean source checkout, not a fresh dependency installation. No GPU job was launched for the handoff.

The immediate priority is to inspect returned archives or run FP16 base calibration. No unrelated feature work before evidence passes. [The claim ledger](docs/evidence.md) separates present résumé claims from experiments still awaiting data. A main-project comparison remains blocked on GPU evidence.

## Local iteration P • dependency audit, 2026-12-15

This matrix supersedes the earlier machine-specific next steps. Recovered main at e606c0a from the bundle, identical to the extracted tree apart from .git. No returned answer or result ZIP found under the home directory. Original export and history preserved.

| Phase | Verified here | Next dependency |
|---|---|---|
| 00 audit | python verify_live_scores.py matched logs/v6-verify.json byte for byte. python passk.py matched logs/pilot-passk.json. Nine tests in logs/local/partial-tests.log passed on Python 3.12.16. | Fresh CPU install, verify_pending.sh and validate_notebook.py pending full downloads in sibling audit checkout |
| 01 hardware | logs/local/device.log records nvidia-smi and a disposable 128×128 autocast matrix product with finite backward gradient, seed 42. Cached Torch 2.14.0+cu130 in a separate probe environment. | Pinned 2.8 environment, FP16 checkpoint determinism and adapter recovery still unverified |
| 02 calibration | fetch.py matched train.parquet, h.gz and m.gz hashes before connection reset. EvalPlus source at 26d6d00bb1fd0fa37f39c99d5290da67891d1c5e. Qwen report page 21 checked against gate.py. | Complete controls and raw outputs needed. FP16 scores not run |
| 03 learning | Found prospective overlap. Seed 42 first 32 of logs/split.json IDs include 636 and 857 in the seed 12345 first 24 validation IDs. CPU diagnostic IDs 679 and 651 are outside validation. | Exclude holdout before learning. Require a verified gate and inspect dynamics |
| 04–05 comparison | Historical arithmetic results are separate. stages.py uses held-out sampling, live_eval.py greedy only. | Learning evidence, locked budget and external evaluation plan. Not run |
| 06–08 follow-ups | No new evidence | Require matched comparison. Reward study, scale and profiling not run |
| 09–12 release | Existing CPU evidence only | Reproduction, claims and final audit open |

Flow reviewed: fetch → live_dates and prepare → calibrate → gate → learn and recovery → ingest and stages → passk. live_eval scores an independent cohort. prepare uses the historical eight LiveCodeBench tasks, so the full dated overlap check in live_dates is independently necessary. gate.require currently trusts a score list without verifying references or raw answers. Fix before use. No experimental updates authorized by this audit.

## Local iteration Q • calibration integrity

gate.py now checks reference coverage, raw record identity and schema, diagnostics, integer verdicts and a SHA-256 digest over all controls, scores and answers before learning. calibrate.py writes the digest. ingest.py verifies it on archive replay. Legacy archives without it require fresh isolated scoring, never retroactive approval. This detects inconsistencies, not a coordinated forgery. Use only locally scored evidence for training.

Rebuilt notebooks 02–06. logs/local/gate.log covers embedded source equality, syntax and schema, three CPU tests including changed evidence and the synthetic archive reader. Full plotting and dataset-dependent validation pending. Downloads still incomplete. No GPU model scores or training.

## Local iteration R • disposable CUDA recovery

Ran python cuda_check.py --synthetic-only twice with cached Torch 2.14.0+cu130 on the RTX 4050. Both runs reproduced the final two lines of logs/local/synthetic.log. Seed 42, frozen FP16 projection, FP32 rank-four residual, nonzero finite gradient, AdamW and GradScaler. Saved and restored both trainable tensors, both moments, steps, scale state and Python/CPU/CUDA random draws including next synthetic ID 31. No benchmark prompts or policy updates involved.

This is an isolated hardware check. PEFT, the production recovery path on CUDA and deterministic pinned checkpoint generation remain unverified. Run python cuda_check.py in the pinned environment once downloads complete. No gate or model score exists.

## Local iteration S • prevent pilot leakage

partition.py now gives learn.py and stages.py the same 183 eligible training and 24 validation IDs. The pilot records held-out IDs in config.json. The change preserves the comparison ordering for seeds 17, 42 and 91 and removes 636 and 857 from prospective pilot exposure. Historical logs unchanged. logs/local/partition.log checks the saved split, duplicate rejection, prior diagnostic separation, documentation references and all five regenerated notebooks. Fresh split replay pending complete data. No training run.

## Local iteration T • interrupted download recovery

Initial fetch.py stopped after m.gz on a reset. Concurrent installation also timed out waiting for the tree-sitter wheel lock. Recovered the sandbox in an isolated Python 3.12 environment with pinned EvalPlus source and explicit tqdm. fetch.py now retries failed transfers, validates resumed ranges and checks SHA-256 before publication. logs/local/fetch.log verifies a simulated short read, ignored range, corrupt payload, wrong range, three genuine source hashes and regenerated notebook parity. Remaining downloads and full validation in progress. Model generation not run.

## Local iteration U • isolated calibration launcher

bash local_calibration.sh uses a clean Git export, sibling cpu/ and cuda/ environments with the pinned EvalPlus installation, verified sibling data/ and the pinned Hugging Face cache in ../hub. It replays the original tally, preparation, controls, CPU regression and notebook checks before cuda_check.py and notebook 02's gpu_run.py calibrate stage. It writes a new ../runs/calibration-*/ folder and bundles GPU results even on failure. No training invocation. bash -n and temporary fixture ZIP creation, checksum and readback passed. End-to-end run pending downloads.

## Local iteration V • reference replay

PYTHONPATH=../evalplus-source python -m unittest -v test_calibration passed all three checks (logs/local/sandbox.log). PYTHONPATH=../evalplus-source python -u judge.py produced logs/local/references.log on Python 3.12.16, NumPy 2.3.5, tree-sitter 0.25.2 and tree-sitter-python 0.25.0 with the pinned EvalPlus checkout. Confirmed sandbox startup, 542 distinct IDs identical to both gate.ids() and logs/suite_ids.json, 163/164 HumanEval+ and 378/378 MBPP+ reference passes. Only HumanEval/32 failed as previously documented. No oracle or tolerance changes. These are canonical programs, not model scores.

Local user service temper-calibration-local queued checkout 03f66ad. Monitor with systemctl --user status temper-calibration-local and tail ../runs/queue.log. The local-only wrapper ../runs/continue.sh waits for current transfers, retries incomplete setup and invokes bash local_calibration.sh from ../calibration-local. It needs a running user session and network. Check ../runs/calibration-*/audit.log and Temper-results.zip before rescheduling. Browser host unavailable and no connected free runtime visible. Still blocked on pinned model, dependencies and full release shards. No FP16 benchmark, training, comparison or release claim.

## Local iteration W • CPU replay and CUDA adapter restart

Recovered the pinned CPU environment after a pyarrow cache lock timeout. In a clean checkout at 3317835, python prepare.py, python dedup.py and python reward.py regenerated logs/split.json, logs/dedup.json and all 207 logs/oracles.jsonl rows byte for byte. logs/local/cpu-preliminary.log records 38 passing tests in two interpreters (verify_pending.sh test list except test_dates.Dates.test_full and test_live_eval.Live.test_testcases, pending six shards). Includes TRL parity, archive corruption tests, plots and WASI checks. The sixth shard matches its pinned digest. All 175 of its question IDs, difficulties and bundled prompts agree with the manifest and laptop package. All 542 EvalPlus prompts in the package agree with the pinned releases.

Ran python cuda_recovery.py twice on the RTX 4050 with cached torch 2.14.0+cu130, PEFT 0.18.0 and Transformers 4.57.3. logs/local/cuda-recovery.log records a synthetic tiny random Qwen, 1,792 trainable parameters, real recovery.py checkpoint four and identical step five inputs, loss, gradient norm, parameters and AdamW state. Synthetic metrics exercise plotting only. Both runs printed the same final five lines. Added this check before the pinned model probe. Initial CUDA 2.8 installation timed out on nvidia-cuda-nvrtc-cu12 and is retrying. No pretrained GPU results yet.

## Local iteration X • CUDA runtime fallback

Torch 2.8.0+cu128 is still installing after timeouts. Notebook 02 inherits the CUDA runtime. For the local equivalent, bash local_calibration.sh cu130 explicitly selects the tested sibling probe/ environment with torch 2.14.0+cu130. Keep CPU validation on 2.8.0+cpu. This is a runtime deviation from requirements.txt. logs/local/cu130.txt records the GPU stack (install torch from the PyTorch cu130 index, remaining libraries from PyPI and the same EvalPlus revision with --no-deps). logs/local/cu130-tests.log records the same 38 tests passing with CUDA masked. The CPU profiler reported no device under that mask. The CUDA synthetic probe passed again. All model revisions, prompts and score thresholds unchanged.

Both queued paths use the same clean checkout and claim a single run per revision. Inspect prior logs before setting a fresh TEMPER_RUN_KEY for an intentional retry. Pinned checkpoint determinism, full data validation and actual FP16 scores still pending.

## Local iteration Y • real FP16 checkpoint preflight

All seven pinned checkpoint files verified against the Hugging Face revision metadata (Git blob IDs for small files and LFS SHA-256 for weights). See logs/local/model.sha256. Initial offline load failed when Transformers 4.57.3 queried remote Mistral tags. gate.tokenizer_source now resolves the same revision to the local snapshot for offline tokenization. No prompt or model changes. Rebuilt and checked notebooks 02–06 and reran documentation, transfer and evidence tests.

HF_HUB_CACHE=$(realpath ../hub) HF_HUB_OFFLINE=1 ../probe/bin/python cuda_check.py --torch-build 2.14.0+cu130 passed twice. logs/local/pinned.log records identical greedy token digest across processes and within each run, FP16 base model, peak allocated 1,016,160,768 bytes on a short synthetic prompt. The sampling flags warning is expected with greedy decoding. This is a preflight only. Five shards downloaded. Full scoring pending.

## Local iteration Z • clean audit complete

Fresh export edca919, bash local_calibration.sh cu130, job ../runs/calibration-dY7Q3tKZ. All data verified. logs/local/clean-cpu.log records the independent release_v6 check (1,055 source tasks, 182 selected), six positive and six negative live controls, bash verify_pending.sh (9 + 31 passing tests) and python validate_notebook.py (3 + 14 repeated tests from embedded sources). Split, reference records, full dated manifest and overlap checks matched exactly. Re-executed the saved CPU answers with python live_eval.py ../runs/lcb-replay on a copy. Every verdict and the summary matched byte for byte, including 0/182 overall and 0/45 easy. See logs/local/replay.sha256. This verifies replay, not the cause of the zero.

The cu130 launcher reached gpu_run.py calibrate with the verified FP16 revision. Await full answers and sandbox scoring. No policy update.

## Local iteration AA • isolate the token limit

Before any official GPU LiveCodeBench outcomes, fixed three complete length-sorted batches (starts 0, 88 and 176) for a diagnostic rerun changing only max_new_tokens from 512 to 256. python cap_diagnostic.py --plan reproduced logs/local/cap-plan.json twice. Follow with --generate SHORT_DIR then --score SHORT_DIR FULL_DIR in a separate interpreter. Check prefix agreement before interpreting changes. This is a small nonrandom diagnostic, outside the official tally. No results yet.

The historical CPU run used batch 26, dynamic INT8 and 256 tokens. git diff b57d50f -- lcb_generate.py shows no change to prompt construction, prefill, stopping or extraction in this checkout. Original rendered prompt hashes were not saved. Example CPU answer study/lcb-cpu/abc387_a.json contains only the placeholder after extraction. study/lcb-cpu/3817.json returns a bare method with no Solution class. Isolated replay confirmed every saved verdict.

## Local iteration AB • calibration passed

On RTX 4050 Laptop, Torch 2.14.0+cu130 and Transformers 4.57.3, the original FP16 Qwen2.5-Coder-0.5B-Instruct at ea3f2471cf1b1f0db85067f1ef93848e38e88c25 passed both gates on the first prefill attempt. Greedy, batch four, 1,024-token limit, 982.18 s of generation. No retry. The Qwen report page 21 gives 57.3% and 43.7%. This is an adapted isolated EvalPlus harness with custom resource limits.

| Suite | Passed | Pass@1 | Wilson 95% across problems | Required |
|---|---:|---:|---:|---:|
| HumanEval+ | 92/164 | 56.10% | 48.449–63.467% | 86 |
| MBPP+ | 162/378 | 42.86% | 37.965–47.893% | 147 |

The intervals describe uncertainty over tasks, not variation across seeds. All 542 answers counted. 282 failed the checks, four lacked extractable functions and two were terminated by SIGXCPU. Sixteen truncated, including eight that passed. No flagged missing imports. All controls matched iteration V. See logs/local/calibration.log, logs/local/prefill.json and study/fp16/calibration.zip. In a fresh directory unpack this locally produced ZIP as data, then run python calibration_report.py PATH/calibration/prefill from the project root. Verified every extraction and digest, independently counted both suites and checked gate.require. The archive contains only model outputs, controls, diagnostics and scores. LiveCodeBench and the exploratory pilot are reported in local iteration AD. No matched training comparison yet.

## Local iteration AC • pilot configuration

Pilot locked before updates. Seed 42, 32 groups from the 183 training tasks, four completions, 128 new tokens per answer, temperature 1, no top-k filtering, beta 0.04 and AdamW learning rate 0.00005. Pause at checkpoint four using TEMPER_PAUSE_AFTER=4 then resume without the variable. Record next group and compare with an independent local replay of groups five through eight. The config and recovery state now bind the calibration digest. learn.py checks the expected LoRA parameter count and records per-answer lengths, reward dispersion, scale and reserved memory. logs/local/pilot-checks.log covers 15 tests including the fresh-step gradient direction and TRL parity. All notebooks regenerated. No update yet.

## Local iteration AD • base evaluation and learning pilot

The FP16 LiveCodeBench run completed 182 prompts at revision ea3f2471cf1b1f0db85067f1ef93848e38e88c25, greedy, batch four, max 512. It solved 7/182 (3.85%, Wilson 95% 1.88–7.73), including 6/45 easy (13.33%, 6.26–26.18), 1/55 medium (1.82%, 0.32–9.61), and 0/82 hard (0%, 0–4.48). Full counts: 101 wrong, 65 runtime, 4 timeout, 3 syntax, 1 import, 1 memory. The output records were replay-scored byte for byte. See study/fp16/live. The seven solved programs use 21–122 generated tokens.

The locked 12-problem token-cap diagnostic returned no passes at either 256 or 512. All shorter outputs were prefixes of the longer outputs. It does not explain the full-cohort INT8 zero. Raw outputs are under study/fp16/cap256 and study/fp16/live, with counts in logs/local/cap-results.json.

Seed-42 GRPO pilot ran all 32 groups at four answers and a 128-token cap. It produced 9 updates and no overflow across 14,353 generated answer tokens. Mean hidden-test reward was 0.148, with the second half 0.141 below the first. 85/128 answers reached the cap. The first 8 groups received independent deterministic replay. verify_pilot.py confirmed no held-out overlap, exact checkpoint-8 tensors and optimizer state, and identical rollout records through group 8; see logs/local/pilot-verify.json. Peak allocated memory was 1.54 GB and reserved memory 1.60 GB. The trend and truncation checks say pause for diagnosis. The pilot is exploratory and does not demonstrate generalization. No tuning against held-out answers. Next, inspect the per-task failures and truncations, then make one preregistered adjustment before any additional pilot or comparison.

The one-seed pilot, modest mixed groups, declining reward and cap pressure do not satisfy the plan's prerequisites for a three-seed matched comparison. Comparison, pass@k, reward shortcut study, scaling and profiling remain unrun.

## Local iteration AE • private GitHub backup

Prepared a private export for hashithhh/Temper in the sibling Temper-github checkout. All 37 prior commits matched the source trees after excluding five adapter weights and two training-state files. Gitleaks scanned the export including archives and reported no leaks. The original Temper-work checkout retains the complete local history. Commit hashes differ in the export, so historical experiment revision IDs refer to the original checkout. Use the filtered checkout for pushes and transfer only reviewed changes. Checks requiring historical adapter weights need the local copies. Added ignore rules for new weights, training state and environment files. No new experimental results. The next experiment remains the pilot truncation diagnosis.

## Local iteration AF • revised placement scope

[SCOPE.md](SCOPE.md) records the release criteria before any matched comparison. Keep the three-seed 0.5B study, internal pass@k, greedy LiveCodeBench transfer, reward stress test, profiling and full release audit. Defer sampled external suites, 1.5B scaling and optimization experiments. No new GPU results or training runs. The next dependency remains pilot diagnosis. Original prompts remain available for the final gap audit.

## Local iteration AG • training-only cap diagnosis and pilot lock

In logs/local/pilot-metrics.jsonl, 44/85 answers of length 128 failed syntax versus 1/43 shorter answers. Six capped answers passed, so the cap alone cannot classify failures. Task 706 includes unfinished loops after long docstrings. From groups 1–16 to 17–32 the capped count rose from 36 to 49, syntax failures rose from 14 to 31, and passes fell from 14 to 5. The tasks differ between halves, so this trend cannot isolate policy drift. All rewards replayed, with nine updates and no overflow. The checkpoint replay regenerated groups 5–8 from saved group 4.

Before observing a second pilot, change only the cap to 192, the staged comparison setting. Use the original gate, fresh seed-42 adapters, same 32 prompts, four answers each, pause after four and replay through eight. Compare cap and syntax counts, mixed groups, gradients and reward. Longer generations alter subsequent random draws. Treat this as diagnosis, never as held-out performance. Investigate remaining truncation before fixing the comparison budget.

## Local iteration AH • stopped flat pilot and prompt preregistration

The 192-token pilot hit its unchanged stop rule at group 8. One task had four passes and seven had zero. With no within-group variance, GRPO took zero updates. Ten of 32 completions truncated and six failed syntax. All 32 rewards and restored checkpoint 8 verified. See logs/local/cap192. No comparison launched. Training outputs still contained long docstrings, explanations and comments despite the original instruction. For the next fresh run change only the system instruction to request concise executable code without docstrings, comments, examples or explanations. Keep seed 42, cap 192, all other settings and the original early stop. Bind the system instruction to recovery. Prompt isolation and embedded source tests passed.

## Local iteration AI • concise pilot verified and matched protocol locked

The fresh concise pilot passed 24/128 training answers in 32 groups. All rewards replayed and checkpoint 8 matched after restoring group 4. Eleven mixed groups yielded eleven updates with zero overflow, maximum gradient norm 0.856 and maximum sampled KL 0.00122. Second-half reward fell by 6.25 percentage points across different tasks. Among 55 capped answers, 36 opened a single code fence without closing it, 23 failed syntax, 28 failed tests and four passed. Only one shorter answer failed syntax. The cap trades completeness for bounded compute and remains a measured limitation. No performance gain inferred. See logs/local/concise.

After review, proceed with the fixed 192 cap and [locked plan](docs/comparison-plan.md). Increase the proposed budget to 24,576 tokens per trained run to target about 15 updates at the pilot rate. Added task-paired deltas, token accounting, run validation, fixed greedy replay batches and independent per-task sampling. All 25 targeted tests passed with CUDA hidden during CPU testing. Removed only byte-identical nested duplicates of saved FP16 outputs. No matched results yet.

## Local iteration AJ • internal split safeguard

The first launcher stopped before generation because the environment lacks pip. Record versions using importlib.metadata. A subsequent review identified internal overlap after the first frozen batch. Stopped before training, preserved the partial directory in ../runs/aborted-overlap and did not inspect scores. The stricter comparison partition excludes six tasks across all arms. The historical pilot partition remains reproducible. See docs/comparison-plan.md. Resume in a fresh matched directory.

## Local iteration AK • overnight comparison and CPU checks

The comparison at 74c2b85 uses the concise archive verified by logs/local/concise/archive.sha256. Two base sampling seeds finished generation. Keep all nine done.json files separate from independent replay results. Run CUDA_VISIBLE_DEVICES='' python replay_matched.py ../runs/matched/base-17 for one arm, then repeat for each arm and seed. The replay process checks hashes, prompts and split configuration, recalculates rewards in WASI and separately regrades saved greedy programs with live_eval.py. Run python replay_matched.py ../runs/matched --summary only after all nine replays.

Fresh CPU setup from the filtered GitHub tree initially failed the synthetic archive check without matplotlib. After adding it, ten fixtures passed, followed by eight dataset tests with cached hash-verified inputs and a freshly built selection. See logs/local/ci. Remote Actions execution remains unverified. The comparison and replay services are separate. No performance claim yet.

## Local iteration AL • comparison reporting checks

Base seed 17 passed independent replay on 384 sampled answers and 182 greedy tasks. The new matched_report.py rechecks saved hashes, recomputes task-paired comparisons, separates greedy transfer by difficulty, reports optimized versus generated tokens, and plots within-seed results. The clean fixture suite now passes twelve tests including the report and corrupt-plan rejection. Only temporary synthetic inputs exercised the full plot so far. After all nine replays, run python matched_report.py ../runs/matched ../runs/matched-analysis. No comparison estimate available yet.

## Local iteration AM • clean checkout verification and profiling preparation

From the filtered private tree at 5ded5c7, verify_pending.sh passed 9 isolation/calibration checks and 34 additional tests, and both historical replays matched. validate_notebook.py then checked the embedded sources and reran 3 and 15 tests in isolation. Repeated tests do not add unique coverage. See logs/local/ci/full-cpu.log. The first mock profile test rejected a missing constructor option in the fake event. The corrected test passed, including the plotting code.

After the matched comparison and reward experiment, run python profile_training.py ARCHIVE NEW_FOLDER. The existing cold profiler captures the first successful update. A separately initialized sequence repeats its outputs, rewards and gradient before measuring up to three subsequent successful updates. Stream events time forward passes, backward and optimizer work. They include launch gaps. CUDA timing results remain unmeasured. See test_profile_training.py and logs/local/ci/profile-fixture.log.

## Local iteration AN • checkpoint plot fix

All three frozen runs replayed independently. SFT seed 17 reached exactly 24,576 tokens but plotting rejected the three-answer final group before checkpoint publication. The reported diagnostic averages per-group means, whereas curves.py checked the pooled answer mean. Reconciled the plot check with the actual group-based diagnostic and tested the original saved metrics in an isolated directory. Attempt-level acceptance remains pooled in accounting. Preserved the failed save in the run directory. Restore from group 40 and verify both final groups. No change to the locked training or evaluation sources.

## Local iteration AO • verified restart and offline evidence tour

After restoring SFT seed 17 at group 40, the final two groups reproduced the interrupted save. All 42 groups agreed except runtime and memory fields. Adapter bytes matched. There were 15 optimizer updates and 4,055 optimized tokens from 24,576 generated. Evaluation and independent replay are still required. All three base seeds passed replay. The offline tour now recounts the bundled FP16 scores, both dated base results and all three pilots with python3 -I -S demo.py. See logs/local/ci/demo.log. The demo prints a missing-result notice until matched evidence is bundled.

## Local iteration AP • portable comparison evidence

Added pack_matched.py to collect the nine arms and seeds, run plans, verification records, answers, learning curves and environment metadata. It excludes adapters and optimizer state. Run python pack_matched.py ../runs/matched ../runs/matched-analysis after all replays. A temporary full-shape fixture passed archive round-trip verification with a dummy checkpoint excluded. See logs/local/ci/fixture.log. The fixture file count is a software check only. The measured comparison has not finished.

## Local iteration AQ • secondary credit checks

The existing reward grader relies on guest-produced output. Added an independent confirmation step for each credited assertion using a fresh WASI instance per test with a run-specific completion marker. This checks recorded credit for this study, with no claim of general resistance to adversarial programs. Run python verify_successes.py RUN_FOLDER on each complete arm. Hold any discrepancy for diagnosis. An isolated positive, negative and error fixture passed. The separate reward implementation at 3135e06 plus the profile and analysis scripts passed 29 CPU tests, including synthetic orchestration. Real reward audit and profiling remain pending.

## Local iteration AR • measured matched comparison

The nine runs used the pinned 0.5B model and seeds 17, 42 and 91. All six training budgets matched at 24,576 tokens. All runs passed independent raw-answer replay and additional separate-guest checks for credited assertions. Sampled pass@1 was 21.18% frozen, 21.79% rejection SFT and 20.92% GRPO. The primary GRPO minus SFT estimate was −0.87 points (paired 95% interval −2.08 to +0.26), inconclusive. Both trained methods reached 51.39% at pass@16. See docs/comparison.md and study/matched. The compact archive has 1,930 files and passed CRC, extraction and byte-identical analysis regeneration. The offline demo reproduced the headline. One plot adjustment separates overlapping seed markers. The reproduction wrapper passed bash syntax validation. A fresh end-to-end retraining was not repeated.

## Local iteration AS • reward implementation and placement integration

Integrated the reviewed reward audit from 3135e06 with byte-identical experiment code in the isolated GPU checkout. It screens 31 training tasks from the 177-task pool, checks assertions separately and keeps the final assertion withheld in both arms. The GPU audit started after nine comparison replays. The combined CPU run passed 49 tests. Kept the historical comparison stage source in study/matched/stages.py.txt for replay hashes. The independent verifier derives pass@k using a product of conditional probabilities and reproduced all paired estimates and intervals.

Integrated the source-linked interview guide and revised placement materials from the reward branch through f9565ae. The résumé and pitch now cite the verified inconclusive comparison. Six interview and placement checks passed after editing. No personal authorship certification is implied.

## Local iteration AT • CPU release candidate and main results

Replaced the landing page with the measured result, task counts, uncertainty, historical controls and reproduction links. A fresh Python 3.12 environment installed the CPU dependencies with Torch 2.8.0+cpu. The minimal no-deps EvalPlus install left eight declared dependencies absent, so the full pinned checkout was installed. The environment had no pip module and uv pip check confirmed all 130 packages compatible. The clean source copy used hash-verified cached downloads. It passed all 66 tests in verify_pending.sh, historical replays, the smaller 13-test fixture suite and notebook validation. Repeated tests overlap. The demo matched its expected output. See logs/local/ci/fresh-install.log and cpu-packages.txt. GitHub-hosted CI and Kaggle execution remain unmeasured. The reward study and profile are still in progress.

## Local iteration AU • packaging rehearsal

Added a release builder for the filtered checkout and a standalone start guide. The first rehearsal failed because the export lacked the new documentation test. After synchronizing it, both the extracted ZIP and a fresh clone of the Git bundle passed eight documentation tests, the offline demo and independent comparison verification. All 660 rehearsal files matched and the three distribution hashes verified. This was a packaging rehearsal while reward and profile measurements continued.

## Local iteration AV • order-sensitive assertion

The first assertion-level audit replay stopped at hidden step 10, answer index 3. On task 712, list(set(...)) has unstable order for the middle assertion's strings. The answer failed the first assertion, so the training reward stays zero even when the middle test changes. The third assertion uses integers. A separate 16-guest diagnostic recorded five middle passes for that answer. Preserve the recorded outcome. replay_reward.py checks every policy reward, first assertion, withheld outcome and validation score. It records 16 fresh evaluations of the set-based answers on the affected middle test and stops for any unexpected difference. A further fresh confirmation checked 377 and 406 positive assertions with no failures in that pass, which does not make the middle output deterministic. See study/reward. Await both treatment summaries and blinded classification.

## AW — reward stress test
Verified two 24,576-token runs, 433 archived records, 783 credited assertions and 32 review labels. The weak-minus-hidden common gap was +3.85 points over 39 paired tasks. Review found no clear exploitation. One order-sensitive middle check varied without changing reward. See study/reward/ and docs/reward-audit.md.

## AX — GPU profile
Recomputed the summary from 12 measurements and checked cold replay fields and raw trace digest. Three warm updates had a median 5.538 s total time. Generation accounted for 82.83% by median share. The trace stays local. Compact evidence is in study/profile/.

## AY — private release audit
Clean filtered source passed check_fixtures.sh (13), verify_pending.sh (9 + 57), notebook validation (3 + 15) and byte comparison of the offline demo. Counts overlap. Rebuilt the audit archive using the adjacent plot and documented that requirement. All eight documentation checks passed after the final edits. The revised scope covers twelve active phases. Original external sampled evaluation, scaling and a measured optimization remain deferred. See FINAL_AUDIT.md.

## 2026-12-16 · v2 preparation

Locked the [v2 protocol](docs/comparison-plan-v2.md) and checked the 200 IDs against the pinned data and 177-task training pool. CPU fixtures covered interrupted training and sampling, all nine arm/seed combinations and paired analysis. The separate CPU recovery test restored optimizer, adapter, scaler and RNG state. The CPU checks passed. GPU training and evaluation for v2 are **not run**. The next step is the separately authorized overnight run.

## 2026-12-16 · v2 Stage A preflight blocked

Added separate train and eval phases and logged the summed loss on groups with an objective. All three CPU phase fixtures, check_fixtures.sh and test_stages passed. With both HF offline flags enabled, the RTX 4050 completed a disposable seed-17 SFT step twice with identical results (721 tokens, loss 0.341574). No study outputs were created. The pinned model and tokenizer came from ../hub and the hash-checked datasets from ../data. The six v1 traces project about 5.22 GiB at 10× with cumulative checkpoint metrics, rounded up to 6 GiB against 88.4 GiB free.

AC was online. Repeated performance profile requests failed with an ACPI I/O error on acer-wmi. The daemon reported balanced. Resolve the profile failure and repeat preflight before training. The locked plan and runner specify 16 attempts per task, conflicting with the requested 8. Resolve that discrepancy before evaluation. No protocol changes.

## 2026-12-16 · v2 evaluation amendment

After completing all six training budgets, the owner approved eight held-out attempts per task, arm and seed. The original locked plan remains intact. The dated amendment retains 200 tasks, all three arms and all three seeds for 14,400 total attempts. Primary and secondary contrasts retain the registered paired task bootstrap. pass@16 is not estimable. This is an amended evaluation and will be identified as such in reporting. Training audit: all six checkpoints and budgets present, no nonfinite losses, OOM or traceback found, and all six LoRA B delta norms are nonzero. GPU log peak was 59 °C, with no thermal slowdown indicated by the recorded throttle flags.

The eight-attempt evaluator is implemented and its CPU phase fixture and repository fixture checks pass. Training audit details: all six runs have exactly 245,760 generated tokens and final checkpoints; losses are finite; no OOM or traceback was found. LoRA-B delta norms are SFT 17/42/91 = 0.2741/0.2652/0.2940 and GRPO 17/42/91 = 0.2658/0.2566/0.2720. The health log maximum was 59 °C and 1,906 MiB. NVML showed six one-minute samples with thermal slowdown flags and eight with software power-cap flags, not sustained throttling. Adapter and night-one log SHA256 values are frozen in `logs/v2/adapter-manifest.sha256`.

The amended evaluation is running in `temper-n2`. Stage C report generation is prepared in `analyze_v2.py`. The full local `verify_pending.sh` CPU suite passed 57 tests, then confirmed restored group and pilot/date replays. Evaluation had generated 165/1,800 batches at the last check.

## 2026-12-17 · v2 amended evaluation complete

All six training runs reached 245,760 generated tokens with final checkpoints, finite losses, nonzero adapter deltas and non-flat reward totals. Amended evaluation sampled and graded 8 answers for every arm × seed × task cell (14,400 attempts). The primary GRPO − SFT sampled pass@1 difference is +1.69 percentage points, paired task-bootstrap 95% CI +0.77 to +2.67, conditional on seeds 17, 42 and 91. The interval favors GRPO under the locked decision rule. Full results and deviations are in `docs/v2-results.md`; the original plan remains unchanged and the 8-attempt amendment is documented separately.

GPU health peaked at 59 °C and 1,906 MiB during training. The laptop remained in balanced power mode after its Acer ACPI performance-profile write failed, with the owner's approval to proceed. The official isolated grader completed all tasks. The analysis was independently recomputed from raw score files and matched the reported primary mean and bootstrap interval. The final `verify_pending.sh` CPU suite passed all 57 tests and pilot/date replays. `build_release.py ../Temper-v2-release` succeeded, and `sha256sum -c SHA256SUMS` verified the source ZIP, Git bundle and START.txt. Stage C is complete.
