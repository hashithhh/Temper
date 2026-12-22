#!/usr/bin/env bash
# Run from a clean checkout with sibling cpu/ and cuda/ environments and data/.
# Only the calibration stage of notebook 02 is executed. No learning.
set -euo pipefail
export PYTHONPATH=src
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
unset PYTHONOPTIMIZE
test -z "$(git status --porcelain)" || { echo "Use a clean checkout"; exit 1; }
repo=$PWD
mkdir -p ../runs
# Avoid duplicate GPU work when the original installer finishes after a fallback.
TEMPER_RUN_KEY=${TEMPER_RUN_KEY:-$(git rev-parse HEAD)}
if [[ -n $TEMPER_RUN_KEY ]]; then
    [[ "$TEMPER_RUN_KEY" =~ ^[A-Za-z0-9_-]+$ ]] || exit 1
    mkdir "../runs/claim-$TEMPER_RUN_KEY" || { echo "Run already claimed. Check prior logs before using a fresh TEMPER_RUN_KEY."; exit 1; }
fi
work=$(mktemp -d ../calibration-src-XXXXXXXX)
job=$(mktemp -d ../runs/calibration-XXXXXXXX)
job=$(realpath "$job")
out="$job/Temper-results"
mkdir "$out"
echo "$job"
git rev-parse HEAD > "$out/revision.txt"
git archive HEAD | tar -x -C "$work"
cd "$work"
exec > >(tee -a "$job/audit.log") 2>&1
source ../cpu/bin/activate
python -m analysis.verify_live_scores | cmp - logs/v6-verify.json
python -m evaluation.fetch
python -m evaluation.live_dates | cmp - logs/live-select.log
python -m analysis.verify_release
python prepare.py
python -m reward
cmp logs/split.json "$repo"/logs/split.json
cmp logs/oracles.jsonl "$repo"/logs/oracles.jsonl
python -m scripts.check_live_controls | tee "$job/controls.log"
cmp "$job/controls.log" logs/v6-controls.log
bash verify_pending.sh
python -m scripts.validate_notebook
deactivate
case "${1:-cu128}" in
    cu128) source ../cuda/bin/activate; build=2.8.0+cu128 ;;
    cu130) source ../probe/bin/activate; build=2.14.0+cu130 ;;
    *) exit 1 ;;
esac
export TEMPER_NONCE=$(python -c 'import uuid; print(uuid.uuid4().hex)')
export HF_HUB_OFFLINE=1
export HF_HUB_CACHE=${HF_HUB_CACHE:-$(realpath ../hub)}
function bundle_results() {
    python - "$job" <<'PY'
import hashlib, shutil, sys
from pathlib import Path
root = Path(sys.argv[1])
archive = Path(shutil.make_archive(str(root / "Temper-results"), "zip", root, "Temper-results"))
with archive.open("rb") as f:
    (root / "sha256.txt").write_text(hashlib.file_digest(f, "sha256").hexdigest() + "\n")
PY
}
trap bundle_results EXIT
(
    echo "python -m scripts.cuda_recovery && python -m scripts.cuda_check --torch-build $build && python -u -m scripts.gpu_run calibrate Temper-results"
    python -c 'from importlib.metadata import distributions; print("\n".join(sorted(d.name+"=="+d.version for d in distributions())))'
    python -m scripts.cuda_recovery || exit 1
    python -m scripts.cuda_check --torch-build "$build" || exit 1
    python -u -m scripts.gpu_run calibrate "$out" || exit 1
    python -c 'import gate, os, sys, pathlib; gate.require(pathlib.Path(sys.argv[1]), os.environ["TEMPER_NONCE"])' "$out/calibration"
) 2>&1 | tee "$out/run.log"
bundle_results
trap - EXIT
python -c 'from evaluation import ingest; import sys; print(ingest.read(sys.argv[1])[0])' "$job/Temper-results.zip"
