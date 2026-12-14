---
base_model: Qwen/Qwen2.5-Coder-0.5B-Instruct
library_name: peft
pipeline_tag: text-generation
---

# Temper / rejection-sampling SFT

Rank-8 LoRA adapter for Qwen2.5-Coder-0.5B-Instruct. Training used 4 optimizer steps over 8 original arithmetic prompts on CPU. This small adapter is for reproducibility and teaching. See the repository README and experiment report for exact settings, limitations and evaluation.

Use the pinned base revision in adapter_config.json with PEFT. Base weights must be obtained separately. Treat generated code as untrusted. No general coding quality or safety claims are made.
