# Temper

A small, reproducible study of execution feedback for Python code generation. The experiment compares an untouched Qwen2.5-Coder-0.5B-Instruct checkpoint with two independently trained LoRA adapters. A third adapter tests how a weak reward can be misleading.

**Scope.** This is a single-seed CPU experiment with eight training prompts and four different evaluation prompts. It tests the training and evaluation code. Four tasks cannot establish an improvement in general software engineering ability. No GPU benchmark or public benchmark scores are claimed.

## Read the results

Open [the interactive report](../results/Temper-Report.html) in a browser. Expand a task to inspect the code behind each score. The file is self-contained and has no tracking or external scripts. To recompute it offline from the included rollouts, use Python 3.12 from the repository root.

    export PYTHONPATH=src
    python -m analysis.report results

This command regrades every candidate, checks scores against the training logs and rebuilds the report. It does not download the model. [Results](pilot-results.md) gives a short summary.

## Run the pilot again

Use Python 3.12 on Linux or WSL. A CPU build of PyTorch is sufficient. The first model load requires about 1 GB of weights and a connection to Hugging Face. The checkout omits both the adapters and base weights.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements.txt
    export PYTHONPATH=src
    python -m unittest -v tests.test_audit tests.test_temper
    OUTPUT=replica bash run.sh
    python -m analysis.report replica

Install a compatible CUDA build of torch 2.8.0 instead of the CPU wheel if available. GPU memory use is unverified. For an offline checkpoint set MODEL_PATH to the local directory containing the exact model files. On a different processor or software stack, small changes in sampling can affect all subsequent updates. Choose a fresh OUTPUT directory for each repeat. The runner skips finished phases. If a phase stopped midway, move its directory aside before rerunning. Training restarts that phase from the base model. An adapter snapshot alone does not recover optimizer or RNG state.

After a fresh pilot, load its GRPO adapter and run held-out evaluation.

    python src/temper.py --method eval --adapter replica/grpo/adapter --group 16 --seed 101 --threads 3 --out recheck

For one small test, run the following. A group with all identical rewards yields no GRPO update, so a very short run may not create an adapter.

    python src/temper.py --method grpo --groups 2 --group 4 --out quickcheck

## Design

1. **Rollouts.** Each training prompt gets four independent samples, temperature 1.0, no top-k or nucleus truncation and at most 48 new tokens. Training uses seed 42. The six test cases are absent from the prompt except in the weak-reward experiment.
2. **Verifier.** The input is a single Python function with one return statement. The verifier parses a bounded syntax tree and interprets permitted integer operations. It does not execute arbitrary Python. An import, unsupported syntax, a malformed signature or an arithmetic error receives zero. This is intentionally narrow. A mathematically sound solution outside that subset can fail. The rollouts record the answers so this behavior can be audited.
3. **GRPO.** Within each group, subtract the mean reward and divide by the sample standard deviation plus 0.0001. Skip constant groups. Compute the masked, token-level clipped surrogate, average over each sequence, then over the group. Backpropagate one sample at a time to bound peak memory. One on-policy step per group uses detached current log probabilities for the old policy. Thus the importance ratio is one at that step and clipping is inactive in training. KL weight is zero. The reference test exercises non-unit ratios.
4. **Rejection-sampling SFT.** Generate from the current SFT policy and optimize only fully passing answers. Use the same base, target modules, learning rate, prompts, number of candidates and token cap. Actual tokens and updates may differ. This is not an equal-compute comparison.
5. **Weak reward.** This diagnostic stopped after the first four prompts because of memory pressure. Its summary was reconstructed from complete rollouts and logged timing through that point. The reproduction script runs those four prompts. Expose the first example and train against it alone. Measure how many answers pass that example yet fail other cases. Both prompt and reward change, so this does not isolate a single causal factor or demonstrate intentional hacking. These are online training samples.
6. **Evaluation.** Seed 101, 16 samples per held-out prompt. For n samples with c successes, estimate pass@k as 1 - C(n-c,k)/C(n,k) and average across tasks. The additional grid contains 0 through 49 for a and 1 through 20 for b, excluding the original six pairs. The audit rechecks passing solutions on all 994 new pairs. This is additional input coverage, not 994 new problems.

## Reproducibility and validation

- Model [Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/tree/ea3f2471cf1b1f0db85067f1ef93848e38e88c25). The CPU run used BF16 base weights and rank-8 adapters on q_proj and v_proj with alpha 16, zero dropout, learning rate 0.00005 and AdamW. The model file SHA-256 is f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44.
- Each results folder contains the raw rollouts and a summary. Fresh training phases with updates save PEFT adapter weights locally. The local model path in the logs points to the pinned checkpoint used for this run. For fresh downloads the script uses the public model ID.
- [Checks](../checks.txt) include a comparison with TRL 0.24.0 GRPOTrainer._compute_loss on synthetic log probabilities with masks and clipping. This compares the scalar loss and its gradients with respect to token log probabilities. It does not establish end-to-end trainer parity.
- Wall times exclude load time and include concurrent workloads on one shared CPU. They should not be interpreted as throughput benchmarks.

## Optional public benchmark export

[export_samples.py](../scripts/export_samples.py) produces candidate files for independent evaluation. It does not score or run model-generated Python. It needs a manifest of public prompts. For EvalPlus provide one JSON object per line containing task_id and prompt. For LiveCodeBench provide question_id, question_content and any starter_code. Freeze a post-release date range first and match all task IDs with the selected evaluator release. Include no solutions or private tests.

    python -m scripts.export_samples humaneval human-prompts.jsonl human-samples.jsonl --adapter replica/grpo/adapter
    python -m scripts.export_samples mbpp mbpp-prompts.jsonl mbpp-samples.jsonl --adapter replica/grpo/adapter
    python -m scripts.export_samples livecodebench lcb-prompts.jsonl lcb-samples.json --adapter replica/grpo/adapter

The format tests use fixtures only. For public evaluation, run [EvalPlus](https://github.com/evalplus/evalplus) or the [LiveCodeBench custom evaluator](https://github.com/LiveCodeBench/LiveCodeBench) in a separate isolated, resource-limited environment without credentials or network exposure. This workspace lacked an isolated general-purpose execution service. No HumanEval+, MBPP+ or LiveCodeBench run was performed. The pilot uses Transformers generation. It does not use vLLM or the optional 1.5B model.

## Attribution

The original project idea and fenced-code extraction pattern build on [ziwenx1973/Coding-RL](https://github.com/ziwenx1973/Coding-RL/tree/bfbd7bf3327ee6ed27cb6c0a772bf37680fbbe56). Its MIT notice is included in LICENSE. Temper has a separate training loop, restricted evaluator, custom tasks and analysis. The GRPO method is described in [DeepSeekMath](https://arxiv.org/abs/2402.03300). Model terms apply separately to the base checkpoint.
