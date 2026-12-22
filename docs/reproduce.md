# Reproduce Temper on Linux

Use a fresh checkout and run commands from its root. Keep sibling directories for environments, data, model cache and private runs. A Git checkout is required for the launcher. The historical arithmetic adapters are excluded from the private export. They are unnecessary for the comparison.

## Start with an offline check

For v2, run `python3 -I -S demo.py` with the standard library. With NumPy, run `python verify_v2.py` for the recorded comparisons and report tables and `python study/v2/figure.py --check` for the figure. The [walkthrough](demo.md) explains the paired results. With Matplotlib installed, omit `--check` to regenerate both figures from the saved counts and estimates. See the [v2 protocol](comparison-plan-v2.md) and [amendment](v2-amendment-2026-12-16.md) for the training and evaluation design.

The following commands cover the v1 tour and historical CPU scores.

```bash
python3 -I -S analysis/demo_v1.py
python3 -I -S analysis/verify_live_scores.py
```

These commands read saved files. They neither execute model outputs nor download weights. The second command recounts only the historical CPU evaluation. The matched archive includes generated programs as untrusted text. Never execute them directly.

## CPU setup

Use Python 3.12 on Linux with libseccomp.so.2. The full test suite runs Linux worker tests in their own interpreter before importing Torch. Use a separate process for every live scoring command. The first block reproduces the [CI fixtures](../check_fixtures.sh), including TRL loss and gradient parity, without benchmark data.

```bash
python3.12 -m venv ../cpu
source ../cpu/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-ci.txt
bash check_fixtures.sh
```

For the full suite, continue in that environment. The shell launchers set `PYTHONPATH=src` for the flat modules whose bytes are checked against the v1 manifests. Use the same setting when running individual modules from the root.

```bash
export PYTHONPATH=src
python -m pip install -r requirements.txt
git clone https://github.com/evalplus/evalplus.git ../evalplus-source
git -C ../evalplus-source checkout 26d6d00bb1fd0fa37f39c99d5290da67891d1c5e
python -m pip install ../evalplus-source
python -m evaluation.fetch
python -m evaluation.live_dates
python -m analysis.verify_release
bash verify_pending.sh
python -m scripts.validate_notebook
```

Run setup in a disposable clone if inspecting an existing study. Notebook builds regenerate tracked files. Confirm a clean Git tree before calibration. The [tested CPU environment](../logs/local/ci/cpu-packages.txt) records the versions used alongside the explicitly pinned EvalPlus checkout. Its optional provider libraries are installed to satisfy dependency metadata. No hosted inference or API credentials are used. Running the full suite needs the pinned inputs in [fetch.py](../evaluation/fetch.py). With an existing cache, use `python -m evaluation.fetch --check` and `python -m evaluation.live_dates --check` to validate it offline. Both leave the cache unchanged.

## Check v2 orchestration without a model

`bash run_v2.sh --dry-run` exercises interruption, restart and grading with synthetic values. These fixtures are separate from the measured results. The original GPU run requires the exact local calibration archive identified by [its digest](../logs/local/concise/archive.sha256). A fresh calibration has its own digest. The published counts support statistical replay without that private archive.

## CUDA setup

The measured RTX 4050 Laptop used Torch 2.14.0+cu130. The CPU baseline dependency file pins Torch 2.8.0. The measured run used a separate CUDA environment. Consult the [package inventory](../logs/local/cu130.txt) and [device record](../logs/local/device.log).

```bash
python3.12 -m venv ../probe
source ../probe/bin/activate
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
grep -v '^torch==' requirements.txt > ../probe/dependencies.txt
python -m pip install -r ../probe/dependencies.txt
python -m pip install ../evalplus-source
export PYTHONPATH=src
export HF_HUB_CACHE="$(realpath -m ../hub)"
python - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
from gate import REV
expected = dict(line.split() for line in Path("logs/local/model.sha256").read_text().splitlines())
root = Path(snapshot_download("Qwen/Qwen2.5-Coder-0.5B-Instruct",revision=REV,allow_patterns=list(expected)))
for name,digest in expected.items():
    with (root/name).open("rb") as f:
        import hashlib
        assert hashlib.file_digest(f,"sha256").hexdigest()==digest, name
PY
export HF_HUB_OFFLINE=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3
bash local_calibration.sh cu130
```

The launcher prints a unique calibration directory and checks out a clean snapshot. Retain its manifest, gate and original ZIP. It refuses a duplicate claim for the same revision. Diagnose any failure before intentionally choosing a new TEMPER_RUN_KEY. The initial placement run calibrated before the final study code was assembled. Hardware, package and driver differences can change sampled outputs.

## v1 pilot, comparison and recovery

Set CAL to the printed directory containing Temper-results, then choose an unused output path. The pilot wrapper runs the concise 192-token configuration. The earlier 128-token and stopped pilots are preserved under logs/local. Review mixed groups, reward, truncation and restart evidence against [the plan](comparison-plan.md) before proceeding.

```bash
export JOB=../runs/new-study
bash run_study.sh "${CAL:?set CAL to the calibration job}/Temper-results" "$JOB"
```

Use the same environment and working directory after a restart. Reuse only self-produced checkpoints. Reissue the stage command with identical paths. It validates plans, restores the latest complete checkpoint and resumes unanswered tasks. Unpublished .pending directories are ignored. To resume the pilot itself, export TEMPER_NONCE from your own calibration/gate.json and rerun the `python -u -m learn` command in [run_study.sh](../run_study.sh) with the same relative or absolute output path. Never restore third-party weight or optimizer files.

```bash
export PYTHONPATH=src
export ARCHIVE="$JOB/Temper-results.zip"
python -u -m training.stages compare "$ARCHIVE" "$JOB/matched"
python -u -m training.stages hack "$ARCHIVE" "$JOB/reward" "$JOB/matched/comparison.json"
python -u -m training.profile_training "$ARCHIVE" "$JOB/profile"
```

For a new run, retain the revision and environment alongside the outputs. Complete manual review using [the audit protocol](reward-audit.md). The original nine runs used the pre-audit comparison source at private GitHub revision 70bf71e, with earlier runs at d9f538f before the plot-only fix. The equivalent local revisions are be537f8 and 74c2b85. The original archive digest includes local checkpoint bytes and timestamps. A fresh run must be verified against its own digest. Never copy a recorded approval to a new run.

## Historical v1 result replay

The measured comparison is distributed as a [compact archive](../study/matched/comparison.zip). From the repository root, verify it against the recorded checksum before extracting into a fresh directory. The following commands require the CPU setup. The release retains the [measured stage source](../study/matched/stages.py.txt) for the historical replay hash. New runs must retain their own source revision and archive hash.

```bash
(cd study/matched && sha256sum -c comparison.sha256)
export PYTHONPATH=src
export REPLAY="$(mktemp -d)"
python -m zipfile -e study/matched/comparison.zip "$REPLAY"
python -m analysis.matched_report "$REPLAY" "$REPLAY/analysis"
cmp "$REPLAY/analysis/analysis.json" study/matched/analysis.json
```

The report checks inputs and recomputes statistics. Full fresh-guest rescoring uses `python -m analysis.replay_matched` for each model-seed directory, then its --summary mode on the parent. `python -m analysis.verify_successes` separately checks each credited assertion. These are adapted local evaluation protocols. No official leaderboard result is claimed.

### Rebuild the reward evidence

Use the study Python environment. The plot ships alongside the ZIP. Supply both to the packager, which checks each arm's manifest and recomputes the paired summary and review counts.

```bash
(cd study/reward && sha256sum -c audit.sha256)
export PYTHONPATH=src
AUDIT=$(mktemp -d)
python -m zipfile -e study/reward/audit.zip "$AUDIT/in"
cp study/reward/gaps.png "$AUDIT/in/"
python -m scripts.pack_reward "$AUDIT/in" "$AUDIT/out"
cmp study/reward/audit.zip "$AUDIT/out/audit.zip"
cmp study/reward/review-status.json "$AUDIT/out/review-status.json"
```

The ZIP byte comparison assumes the same Python and compression library. For a different compressor compare the extracted file contents.

## What the checks protect

The [training reward](../src/reward.py) extracts the first fenced block, taking an unclosed block to the end or using the raw answer when there is no fence. For each assertion the harness starts a fresh scope with the setup, candidate and test. It redirects printed output and checks the length and types of the returned Boolean list. Every assertion must pass. A small suite can miss errors, and the harness still trusts guest output. The [credited-assertion replay](../analysis/verify_successes.py) checks archived successes in fresh guests.

The [WASI guest](../src/wasm_runner.py) has no preopened directories, inherited environment or sockets. It has 1.5 billion fuel units, a 128 MiB memory limit, a ten-second epoch timer and bounded output capture. The separate [held-out grader](../evaluation/judge.py) checks isolation and references before scoring candidates. A failed isolation check stops grading. A wrong answer or candidate timeout counts as a failure.

[Recovery](../src/recovery.py) writes the adapter, optimizer, scaler, RNG states, metrics and summary to a pending directory every four groups and at completion. One rename publishes the checkpoint. Restore checks configuration, directory name and step sequence. The [concise pilot](../logs/local/concise/verified.json) resumed after group four and matched the replay at group eight, including optimizer state and tensors.
