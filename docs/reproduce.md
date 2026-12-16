# Reproduce Temper on Linux

Use a fresh checkout and run commands from its root. Keep sibling directories for environments, data, model cache and private runs. A Git checkout is required for the launcher. The historical arithmetic adapters are excluded from the private export. They are unnecessary for the comparison.

## Start with an offline check

```bash
python3 -I -S demo.py
python3 -I -S verify_live_scores.py
```

These commands read saved files. They neither execute model outputs nor download weights. The second command recounts only the historical CPU evaluation. The matched archive includes generated programs as untrusted text. Never execute them directly.

## CPU setup

Use Python 3.12 on Linux with libseccomp.so.2. The full test suite runs Linux worker tests in their own interpreter before importing Torch. Use a separate process for every live scoring command.

```bash
python3.12 -m venv ../cpu
source ../cpu/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
git clone https://github.com/evalplus/evalplus.git ../evalplus-source
git -C ../evalplus-source checkout 26d6d00bb1fd0fa37f39c99d5290da67891d1c5e
python -m pip install ../evalplus-source
bash check_fixtures.sh
python fetch.py
python live_dates.py
python verify_release.py
bash verify_pending.sh
python validate_notebook.py
deactivate
```

Run setup in a disposable clone if inspecting an existing study. Notebook builds regenerate tracked files. Confirm a clean Git tree before calibration. The [tested CPU environment](../logs/local/ci/cpu-packages.txt) records the versions used alongside the explicitly pinned EvalPlus checkout. Its optional provider libraries are installed to satisfy dependency metadata. No hosted inference or API credentials are used. The [fixtures](../check_fixtures.sh) only require NumPy and Matplotlib in addition to the Linux system dependency. Running the full suite needs the pinned inputs in [fetch.py](../fetch.py).

## CUDA setup

The measured RTX 4050 Laptop used Torch 2.14.0+cu130. The CPU baseline dependency file pins Torch 2.8.0. The measured run used a separate CUDA environment. Consult the [package inventory](../logs/local/cu130.txt) and [device record](../logs/local/device.log).

```bash
python3.12 -m venv ../probe
source ../probe/bin/activate
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
grep -v '^torch==' requirements.txt > ../probe/dependencies.txt
python -m pip install -r ../probe/dependencies.txt
python -m pip install ../evalplus-source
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

## Pilot, comparison and recovery

Set CAL to the printed directory containing Temper-results, then choose an unused output path. The pilot wrapper runs the concise 192-token configuration. The earlier 128-token and stopped pilots are preserved under logs/local. Review mixed groups, reward, truncation and restart evidence against [the plan](comparison-plan.md) before proceeding.

```bash
export JOB=../runs/new-study
bash run_study.sh "${CAL:?set CAL to the calibration job}/Temper-results" "$JOB"
```

Use the same environment and working directory after a restart. Reuse only self-produced checkpoints. Reissue the stage command with identical paths. It validates plans, restores the latest complete checkpoint and resumes unanswered tasks. Unpublished .pending directories are ignored. To resume the pilot itself, export TEMPER_NONCE from your own calibration/gate.json and rerun the learn.py command in [run_study.sh](../run_study.sh) with the same relative or absolute output path. Never restore third-party weight or optimizer files.

```bash
export ARCHIVE="$JOB/Temper-results.zip"
python -u stages.py compare "$ARCHIVE" "$JOB/matched"
python -u stages.py hack "$ARCHIVE" "$JOB/reward" "$JOB/matched/comparison.json"
python -u profile_training.py "$ARCHIVE" "$JOB/profile"
```

For a new run, retain the revision and environment alongside the outputs. Complete manual review using [the audit protocol](reward-audit.md). The original nine runs used the pre-audit comparison source at private GitHub revision 70bf71e, with earlier runs at d9f538f before the plot-only fix. The equivalent local revisions are be537f8 and 74c2b85. The original archive digest includes local checkpoint bytes and timestamps. A fresh run must be verified against its own digest. Never copy a recorded approval to a new run.

## Historical result replay

The measured comparison is distributed as a [compact archive](../study/matched/comparison.zip). From the repository root, verify it against the recorded checksum before extracting into a fresh directory. The following commands require the CPU setup. The release retains the [measured stage source](../study/matched/stages.py.txt) for the historical replay hash. New runs must retain their own source revision and archive hash.

```bash
(cd study/matched && sha256sum -c comparison.sha256)
export REPLAY="$(mktemp -d)"
python -m zipfile -e study/matched/comparison.zip "$REPLAY"
python matched_report.py "$REPLAY" "$REPLAY/analysis"
cmp "$REPLAY/analysis/analysis.json" study/matched/analysis.json
```

The report checks inputs and recomputes statistics. Full fresh-guest rescoring uses replay_matched.py for each model-seed directory, then its --summary mode on the parent. verify_successes.py separately checks each credited assertion. These are adapted local evaluation protocols. No official leaderboard result is claimed.

### Rebuild the reward evidence

Use the study Python environment. The plot ships alongside the ZIP. Supply both to the packager, which checks each arm's manifest and recomputes the paired summary and review counts.

```bash
(cd study/reward && sha256sum -c audit.sha256)
AUDIT=$(mktemp -d)
python -m zipfile -e study/reward/audit.zip "$AUDIT/in"
cp study/reward/gaps.png "$AUDIT/in/"
python pack_reward.py "$AUDIT/in" "$AUDIT/out"
cmp study/reward/audit.zip "$AUDIT/out/audit.zip"
cmp study/reward/review-status.json "$AUDIT/out/review-status.json"
```

The ZIP byte comparison assumes the same Python and compression library. For a different compressor compare the extracted file contents.
