#!/usr/bin/env bash
# Linux. Run from the repository root in the prepared CUDA environment.
set -euo pipefail
export PYTHONPATH=src
if (( $# != 2 )); then
    echo 'Usage: bash run_study.sh OWN_CALIBRATION_DIRECTORY NEW_STUDY_DIRECTORY' >&2
    exit 2
fi
src=$(realpath "$1")
test -f "$src/calibration/gate.json"
test ! -e "$src/learning"
export HF_HUB_OFFLINE=1 HF_HUB_CACHE="${HF_HUB_CACHE:-$(realpath ../hub)}"
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0 OMP_NUM_THREADS=3
unset PYTHONOPTIMIZE
mkdir "$2"
job=$(realpath "$2")
out=$job/Temper-results
cp -r "$src" "$out"
export TEMPER_NONCE=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["nonce"])' "$out/calibration/gate.json")
git rev-parse HEAD > "$out/pilot-revision.txt"
exec > >(tee "$job/study.log") 2>&1
pilot=(python -u -m learn --tokens 192 --every 4)
TEMPER_PAUSE_AFTER=4 "${pilot[@]}" --out "$out/learning" | tee -a "$out/run.log"
"${pilot[@]}" --out "$out/learning" | tee -a "$out/run.log"
mkdir "$out/replay"
cp -r "$out/learning/checkpoint-4" "$out/replay/"
TEMPER_PAUSE_AFTER=8 "${pilot[@]}" --out "$out/replay"
mv "$out/replay" "$job/replay"
python -m analysis.verify_pilot "$out/learning" "$job/replay" | tee "$job/verified.json"
python - "$job" <<'PY'
import json, shutil, sys
from pathlib import Path
root = Path(sys.argv[1])
s = json.loads((root/"verified.json").read_text())
if s["groups"] != 32 or not s["updates"] or s["overflows"]:
    raise SystemExit("Stop and diagnose this pilot")
shutil.make_archive(str(root/"Temper-results"), "zip", root, "Temper-results")
PY
echo "Inspect the pilot and log any diagnostic differences before starting comparison."
