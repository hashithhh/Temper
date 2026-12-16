#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 HF_HUB_CACHE="${HF_HUB_CACHE:-$PWD/../hub}"
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0 OMP_NUM_THREADS=3
unset PYTHONOPTIMIZE
mkdir -p logs/v2
exec 9>logs/v2/lock
flock -n 9 || { echo "Another v2 process holds the lock" >&2; exit 1; }
if [[ $# == 1 && $1 == --dry-run ]]; then
    export CUDA_VISIBLE_DEVICES=""
    root=$(mktemp -d logs/v2/fixture-XXXXXXXX)
    exec > >(tee -a "$root/run.log") 2>&1
    python -u comparison_v2.py fixture "$root"
elif [[ $# == 2 && $1 == --run ]]; then
    root=logs/v2/study
    exec > >(tee -a logs/v2/run.log) 2>&1
    date -Is
    test -z "$(git status --porcelain)" || { echo "Dirty checkout"; exit 1; }
    python -u comparison_v2.py generate "$root" "$2"
    CUDA_VISIBLE_DEVICES="" python -u comparison_v2.py grade "$root"
else
    echo "Usage: bash run_v2.sh --dry-run | --run OWN_CONCISE_ARCHIVE" >&2
    exit 2
fi
