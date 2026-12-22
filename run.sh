#!/bin/bash
set -euo pipefail
export PYTHONPATH=src
cd "$(dirname "$0")"
model=${MODEL_PATH:-Qwen/Qwen2.5-Coder-0.5B-Instruct}
root=${OUTPUT:-results}
run() {
 name=$1
 shift
 if [ ! -f "$root/$name/summary.json" ]; then
    python -u src/temper.py --model "$model" --out "$root/$name" --threads 3 "$@"
 fi
}
run grpo --method grpo
run sft --method sft
run base --method eval --group 16 --seed 101
run grpo_eval --method eval --group 16 --seed 101 --adapter "$root/grpo/adapter"
run sft_eval --method eval --group 16 --seed 101 --adapter "$root/sft/adapter"
run exposed --method exposed --groups 4

python -m analysis.report "$root"
python -m analysis.verify "$root"
python -m analysis.summarize "$root"
