# Temper results

Single pilot with eight training tasks and four distinct held-out tasks. Each evaluated model generated 64 answers. The sample is too small to rank methods reliably.

| Model | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 |
|---|---:|---:|---:|---:|---:|
| Base | 18.7500% | 31.8750% | 47.7198% | 61.5210% | 75.0000% |
| Rejection SFT | 15.6250% | 27.7083% | 44.6154% | 63.2459% | 75.0000% |
| GRPO | 17.1875% | 30.0000% | 46.5659% | 61.4510% | 75.0000% |

| Model | Rejected or unsupported | Incorrect | Failed extended checks | Passed both |
|---|---:|---:|---:|---:|
| Base | 47 | 5 | 0 | 12 |
| Rejection SFT | 47 | 7 | 0 | 10 |
| GRPO | 45 | 8 | 0 | 11 |

Each solution passing six initial checks was evaluated on a further 994 pairs. Unsupported Python can be mathematically correct.

## Training

- GRPO made 5 updates from 8 groups, generating 852 tokens in 432.9 seconds of wall time.
- Rejection SFT made 4 updates from 8 groups, generating 873 tokens in 367.2 seconds of wall time.
- Visible-example GRPO made 3 updates from 4 groups, generating 266 tokens in 185.9 seconds of wall time.

Of 5 training samples that passed the visible example, 1 failed a hidden check. This tests the weakness of a single-example reward. It cannot establish deliberate gaming.

## Résumé entry

**Temper | LLM post-training and reinforcement learning**

Implemented a PyTorch GRPO loss and fine-tuned Qwen2.5-Coder-0.5B-Instruct with 540,672 trainable LoRA parameters. Checked loss and gradient agreement against TRL on a fixed batch. Compared GRPO, rejection-sampling SFT and the base model across 192 generated answers on four held-out Python tasks, measuring pass@1 through pass@16.
