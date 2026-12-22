# Numerical claim audit

Values are grouped by source line. Percentages use the reported precision. Version labels, phase IDs, tool names and precision formats identify records or configurations. Link targets are excluded. Historical notes are preserved at the pre-v2 checkpoint.

| Number or label | File and line | Source |
|---|---|---|
| v2 sampled pass@1, +1.69 points, paired 95% CI +0.77 to +2.67, 200 tasks, seeds 17, 42 and 91 | [README.md#L5](../README.md#L5) | [Counts](../study/v2/counts.csv) · [Bootstrap replay](../study/v2/figure.py) · [Task IDs](v2-pool.json) |
| Qwen2.5-Coder-0.5B-Instruct, RTX 4050 Laptop, 6 GB | [README.md#L5](../README.md#L5) | [Protocol](comparison-plan-v2.md) · [Hardware](../logs/local/device.log) |
| v2 arm scores, 4,800 attempts per arm and all three paired intervals | [README figure](../README.md#L7) | [Estimates](../study/v2/comparison.json) · [Counts](../study/v2/counts.csv) |
| +0.60 points (−0.38 to +1.58) versus frozen, +0.83 points at pass@8 for GRPO versus SFT | [README.md#L9](../README.md#L9) | [v2 results](v2-results.md) · [Unrounded paired differences](../study/v2/comparison.json) |
| Groups of four, temperature 1, 192-token cap, 245,760 generated tokens per run | [How it works](../README.md#how-it-works) | [Protocol](comparison-plan-v2.md) · [Run totals](../study/v2/training.json) · [Sampler](../training/stages.py#L211) |
| One FP16 model, rank-8 LoRA | [Implementation](../README.md#what-temper-implements-from-scratch) | [LoRA setup](../training/stages.py#L200) · [Reference pass](../training/stages.py#L262) |
| pass@1, pass@4 and pass@8, 10,000 draws | [Verification](../README.md#verify-v2-in-one-command) | [Bootstrap](../analysis/passk.py) · [Amended design](v2-amendment-2026-12-16.md) |
| 65 wins, 42 losses, 93 ties | [Demo](../demo.py) | [Task splits](../study/v2/comparison.json) · [Replay](../verify_v2.py) |
| 16 to 8 attempts on 2026-12-16, model and benchmark scope | [Limits](../README.md#limits) | [Amendment](v2-amendment-2026-12-16.md) · [Timing](../study/v2/timing.log) · [Study design](comparison-plan-v2.md) |
| v1, 24 tasks, −0.87 points (95% CI −2.08 to +0.26) | [Earlier study](../README.md#L49) | [v1 report](comparison.md) · [Independent replay](../study/matched/independent.json) |
| 2 | [STATUS.md#L3](../STATUS.md#L3) | [study/v2/comparison.json](../study/v2/comparison.json) · [study/v2/counts.csv](../study/v2/counts.csv) |
| Six · 245,760 | [STATUS.md#L7](../STATUS.md#L7) | [study/v2/training.json](../study/v2/training.json) · [logs/local/concise/config.json](../logs/local/concise/config.json) · [logs/local/device.log](../logs/local/device.log) · [stages.py](../training/stages.py) |
| 200 · three · eight · 14,400 | [STATUS.md#L8](../STATUS.md#L8) | [study/v2/comparison.json](../study/v2/comparison.json) · [study/v2/counts.csv](../study/v2/counts.csv) |
| 1 · +1.69 · 95% · +0.77 · +2.67 · 17 · 42 · 91 | [STATUS.md#L9](../STATUS.md#L9) | [study/v2/comparison.json](../study/v2/comparison.json) · [study/v2/counts.csv](../study/v2/counts.csv) |
| 1 | [STATUS.md#L16](../STATUS.md#L16) | [study/v2/prior-status.log](../study/v2/prior-status.log) |
| 2 | [FINAL_AUDIT.md#L3](../FINAL_AUDIT.md#L3) | [study/v2/comparison.json](../study/v2/comparison.json) · [study/v2/counts.csv](../study/v2/counts.csv) · [docs/comparison-plan-v2.md](../docs/comparison-plan-v2.md) · [docs/v2-amendment-2026-12-16.md](../docs/v2-amendment-2026-12-16.md) · [study/v2/timing.log](../study/v2/timing.log) |
| 1 | [FINAL_AUDIT.md#L5](../FINAL_AUDIT.md#L5) | [study/v2/prior-status.log](../study/v2/prior-status.log) |
| 00 | [FINAL_AUDIT.md#L9](../FINAL_AUDIT.md#L9) | [study/v2/prior-status.log](../study/v2/prior-status.log) |
| 01 · 4050 | [FINAL_AUDIT.md#L10](../FINAL_AUDIT.md#L10) | [logs/local/cuda-recovery.log](../logs/local/cuda-recovery.log) · [logs/local/device.log](../logs/local/device.log) |
| 02 · 16 · 92 · 164 · 162 · 378 · 7 · 182 · zero | [FINAL_AUDIT.md#L11](../FINAL_AUDIT.md#L11) | [logs/local/prefill.json](../logs/local/prefill.json) · [logs/local/references.log](../logs/local/references.log) · [study/fp16/live/](../study/fp16/live/) |
| 03 · 9 · 0 · 11 | [FINAL_AUDIT.md#L12](../FINAL_AUDIT.md#L12) | [logs/local/pilot-summary.json](../logs/local/pilot-summary.json) · [logs/local/pilot-verify.json](../logs/local/pilot-verify.json) · [logs/local/cap192/summary.json](../logs/local/cap192/summary.json) · [logs/local/concise/summary.json](../logs/local/concise/summary.json) |
| 04 · 17 · 42 · 91 · 24,576 · Six · 50 · 45 · Three | [FINAL_AUDIT.md#L13](../FINAL_AUDIT.md#L13) | [study/matched/analysis.json](../study/matched/analysis.json) · [study/matched/independent.json](../study/matched/independent.json) · [study/matched/comparison.zip](../study/matched/comparison.zip) |
| 05 · 3,456 · 24 · 241 · 1,152 · 251 · 1 · −0.87 · 95% · −2.08 · +0.26 · 51.39% · 16 · 7 · 182 · 8 | [FINAL_AUDIT.md#L14](../FINAL_AUDIT.md#L14) | [study/matched/analysis.json](../study/matched/analysis.json) · [study/matched/independent.json](../study/matched/independent.json) · [study/matched/comparison.zip](../study/matched/comparison.zip) |
| 06 · 39 · one · 3.85 · 32 | [FINAL_AUDIT.md#L15](../FINAL_AUDIT.md#L15) | [study/reward/gaps.json](../study/reward/gaps.json) · [study/reward/review.json](../study/reward/review.json) |
| 07 · 1.5 | [FINAL_AUDIT.md#L16](../FINAL_AUDIT.md#L16) | [study/v2/prior-status.log](../study/v2/prior-status.log) · [SCOPE.md](../SCOPE.md) |
| 08 · three | [FINAL_AUDIT.md#L17](../FINAL_AUDIT.md#L17) | [study/profile/measurements.json](../study/profile/measurements.json) · [study/profile/profile.json](../study/profile/profile.json) |
| 09 | [FINAL_AUDIT.md#L18](../FINAL_AUDIT.md#L18) | [study/v2/prior-status.log](../study/v2/prior-status.log) |
| 10 · 11 | [FINAL_AUDIT.md#L19](../FINAL_AUDIT.md#L19) | [study/v2/prior-status.log](../study/v2/prior-status.log) |
| 12 | [FINAL_AUDIT.md#L20](../FINAL_AUDIT.md#L20) | [study/v2/prior-status.log](../study/v2/prior-status.log) |
| 1 | [FINAL_AUDIT.md#L22](../FINAL_AUDIT.md#L22) | [study/matched/analysis.json](../study/matched/analysis.json) · [study/matched/independent.json](../study/matched/independent.json) · [study/matched/comparison.zip](../study/matched/comparison.zip) · [study/v2/prior-status.log](../study/v2/prior-status.log) · [logs/dedup.json](../logs/dedup.json) · [passk.py](../analysis/passk.py) |
| zero · six | [FINAL_AUDIT.md#L24](../FINAL_AUDIT.md#L24) | [study/matched/analysis.json](../study/matched/analysis.json) · [study/matched/independent.json](../study/matched/independent.json) · [study/matched/comparison.zip](../study/matched/comparison.zip) · [study/v2/prior-status.log](../study/v2/prior-status.log) · [logs/dedup.json](../logs/dedup.json) · [passk.py](../analysis/passk.py) |
| 17 · six · 177 · 965 · 933 · 10,000 · three · 24 | [FINAL_AUDIT.md#L26](../FINAL_AUDIT.md#L26) | [study/matched/analysis.json](../study/matched/analysis.json) · [study/matched/independent.json](../study/matched/independent.json) · [study/matched/comparison.zip](../study/matched/comparison.zip) · [study/v2/prior-status.log](../study/v2/prior-status.log) · [logs/dedup.json](../logs/dedup.json) · [passk.py](../analysis/passk.py) |
| 541 · 542 · 32 · One · 712 | [FINAL_AUDIT.md#L28](../FINAL_AUDIT.md#L28) | [logs/local/references.log](../logs/local/references.log) · [study/v2/prior-status.log](../study/v2/prior-status.log) |
| 1 | [FINAL_AUDIT.md#L32](../FINAL_AUDIT.md#L32) | [study/v2/prior-status.log](../study/v2/prior-status.log) · [SCOPE.md](../SCOPE.md) |
| 1 · 5 · 7 · 10 · 6 · 9 · 8 | [FINAL_AUDIT.md#L34](../FINAL_AUDIT.md#L34) | [study/v2/prior-status.log](../study/v2/prior-status.log) · [SCOPE.md](../SCOPE.md) |
| 3 | [FINAL_AUDIT.md#L36](../FINAL_AUDIT.md#L36) | [study/v2/prior-status.log](../study/v2/prior-status.log) · [SCOPE.md](../SCOPE.md) |
| 256 | [FINAL_AUDIT.md#L38](../FINAL_AUDIT.md#L38) | [study/v2/prior-status.log](../study/v2/prior-status.log) · [SCOPE.md](../SCOPE.md) |
