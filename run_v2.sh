#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_CACHE="${HF_HUB_CACHE:-$PWD/../hub}"
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0 OMP_NUM_THREADS=3
unset PYTHONOPTIMIZE
usage() {
    echo "Usage: bash run_v2.sh [--phase train|eval|all] [--dry-run | --run OWN_CONCISE_ARCHIVE]" >&2
    exit 2
}
phase=
archive=../runs/pilot-concise/Temper-results.zip
mode=
while (($#)); do
    case "$1" in
        --phase) phase=${2:?missing phase}; shift 2 ;;
        --dry-run) [[ -z $mode ]] || usage; mode=fixture; shift ;;
        --run) [[ -z $mode ]] || usage; mode=study; archive=${2:?missing archive}; shift 2 ;;
        *) usage ;;
    esac
done
[[ -n $mode || -n $phase ]] || usage
phase=${phase:-all}
case "$phase" in train|eval|all) ;; *) usage ;; esac
mkdir -p logs/v2
exec 9>logs/v2/lock
flock -n 9 || { echo "Another v2 process holds the lock" >&2; exit 1; }
if [[ $mode == fixture ]]; then
    export CUDA_VISIBLE_DEVICES=""
    root=$(mktemp -d logs/v2/fixture-XXXXXXXX)
    exec > >(tee -a "$root/run.log") 2>&1
    python -u -m training.comparison_v2 fixture "$root" "$phase"
else
    root=logs/v2/study
    exec > >(tee -a logs/v2/run.log) 2>&1
    date -Is
    test -z "$(git status --porcelain)" || { echo "Dirty checkout"; exit 1; }
    python -u -m training.comparison_v2 generate "$root" "$archive" "$phase"
    if [[ $phase != train ]]; then
        CUDA_VISIBLE_DEVICES="" python -u -m training.comparison_v2 grade "$root"
    fi
fi
