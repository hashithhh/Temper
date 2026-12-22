# Defending Temper’s GRPO loss

The core implementation lives in [temper.py](../src/temper.py#L19). [DeepSeekMath](https://arxiv.org/abs/2402.03300) motivates the group baseline. Temper follows the token-ratio, per-completion reduction used by [TRL v0.24.0](https://github.com/huggingface/trl/blob/v0.24.0/trl/trainer/grpo_trainer.py). The tests compare fixed inputs, losses and gradients. They do not establish identical training trajectories.

## From unit tests to a gradient

**Token likelihood.** Given a prompt and the preceding answer tokens, the model predicts logits $z$. The selected token has log probability $l_t=z_{a_t}-\log\sum_v e^{z_v}$. [learn.py L25–30](../src/learn.py#L25) keeps one extra position, drops the last logit, applies log-softmax in FP32 and gathers the observed token. This shift makes the last prompt position predict the first answer token. Lines 30–32 compute detached entropy $-\sum_v p_v\log p_v$ for logging only.

**Group baseline.** Draw $G$ answers to the same prompt. Hold the execution rewards $R_i$ fixed. The score-function identity $\nabla p=p\nabla\log p$ converts the derivative of expected reward into an expectation of $R\nabla\log p$. A prompt-only baseline has zero expected contribution because $\sum_a\nabla p(a)=0$. GRPO approximates a baseline using the sample mean $\bar R=\sum_i R_i/G$. [temper.py L20](../src/temper.py#L20) centers each reward. This baseline includes the answer itself. For independent samples the expected centered score gradient before normalization is scaled by $(G-1)/G$. The normalized estimator need not be unbiased.

**Normalization.** [temper.py L21](../src/temper.py#L21) uses the sample standard deviation $s=\sqrt{\sum_i(R_i-\bar R)^2/(G-1)}$. The group shares a denominator $s+10^{-4}$, giving $A_i=(R_i-\bar R)/(s+10^{-4})$. The stabilizer is outside the square root. For the illustrative rewards $[1,0,0,0]$, the mean is $1/4$ and $s=1/2$. The positive advantage is $0.75/0.5001$, and the other three are $-0.25/0.5001$. All tokens of each completion share its advantage. [stages.py L248–251](../training/stages.py#L248) skips optimization on uniform GRPO groups and incomplete budget tails, avoiding singleton standard deviations. This also skips a possible KL-only update.

**Importance ratio.** At a fixed context, rewriting an expectation over new actions as an expectation under the old policy introduces $p_\theta(a)/p_{old}(a)$. Taking logs and exponentiating gives $r_t=\exp(l_t-l_t^{old})$ at [temper.py L26](../src/temper.py#L26). This corrects the conditional action distribution, without multiplying ratios across an entire sequence. For one fresh update [stages.py L278](../training/stages.py#L278) uses detached current log probabilities as old values. The forward ratio is one but its gradient is $r_t\nabla l_t$. Reusing these rollouts after an update would require storing the original log probabilities.

**Clipping.** [temper.py L25–29](../src/temper.py#L25) sets $\epsilon=0.2$ and takes

$$g_{it}=\min(r_{it}A_i,\operatorname{clip}(r_{it},1-\epsilon,1+\epsilon)A_i).$$

For $A_i>0$, this reduces to $A_i\min(r,1+\epsilon)$. For $A_i<0$, multiplication reverses the ordering, giving $A_i\max(r,1-\epsilon)$. The objective stops rewarding movement too far in the favorable direction while retaining incentives to undo harmful movement. Clipping is inactive on the fresh single step. The parity tests deliberately exercise both sides.

**Reference penalty.** [stages.py L261–265](../training/stages.py#L261) disables adapters and gradients for the frozen reference $q$. Let $p$ be the current conditional policy. [temper.py L30–32](../src/temper.py#L30) computes $d=\log q-\log p$ and $K=\exp(d)-d-1$. Convexity gives $e^d\ge1+d$, so $K\ge0$ mathematically. With shared support and actions sampled from $p$,

$$E_p[K]=\sum_a p(a)\frac{q(a)}{p(a)}-1+\sum_a p(a)\log\frac{p(a)}{q(a)}=D_{KL}(p\Vert q).$$

This identity concerns the expectation of the value. Differentiating a sampled penalty with fixed tokens is a surrogate. Off-policy samples can also change that expectation. The stage call at [L278](../training/stages.py#L278) supplies $\beta=0.04$. Subtracting the penalty from gains makes it positive in the minimized loss.

**Reduction.** [stages.py L234](../training/stages.py#L234) masks positions with an earlier stop token, including the first EOS in the loss. [temper.py L33](../src/temper.py#L33) computes

$$L=-\frac1G\sum_i\frac{\sum_t m_{it}(g_{it}-\beta K_{it})}{\max(1,\sum_t m_{it})}.$$

The denominator avoids division by zero. Each answer has equal weight regardless of length. The stage computes one answer at a time and divides by group size at [stages.py L280](../training/stages.py#L280) before accumulating gradients at [L288](../training/stages.py#L288). Only the LoRA parameters train.

## Common questions about the loss

1. **Why use multiple answers per prompt?** Within-prompt comparisons reduce dependence on different prompts having different difficulty. They also remove the need to fit a value network.
2. **What happens if every answer is wrong?** The centered rewards vanish. Temper logs the group and skips the update. I would inspect syntax errors, truncation and test failures before adjusting the learning rate.
3. **Why divide by G minus one?** Estimating the group mean consumes one degree of freedom. This matches PyTorch’s default sample variance and the tested TRL configuration.
4. **Why does a ratio of one still learn?** Only the denominator is detached. The numerator remains differentiable. Detaching both would eliminate the policy gradient.
5. **Did clipping explain an observed gain?** No such attribution is justified. Fresh one-step ratios begin at one. Multiple updates on stored samples would make clipping active.
6. **Can KL be negative?** True KL and this pointwise estimator are nonnegative. A tiny negative value can result from floating-point cancellation. A persistent negative value warrants debugging.
7. **Why have both an old and a reference policy?** The old policy defines the sampling ratio. The reference anchors behavior to the original model throughout training.
8. **How does rejection SFT differ?** It maximizes likelihood only on accepted frozen-base answers. GRPO can also reduce probability on relatively poor samples and generates from the current policy.
9. **How fair is the token budget?** Equal rollout tokens control one major cost. Scoring, sequence lengths, gradient work and wall time can still differ. The base has zero training tokens.
10. **Would higher pass@1 prove new capability?** No. It can reflect probability concentrating on existing solutions. I would inspect higher k, paired problem outcomes, uncertainty and contamination before interpreting it.

## v2 findings

GRPO beat rejection SFT by 1.69 percentage points on sampled pass@1. The paired 95% interval ran from +0.77 to +2.67 points. We resampled problems while keeping each problem’s results together. That measures how much the answer might change with a different mix of tasks. It holds the training seeds fixed. The [post hoc analysis](v2-results.md#robustness-post-hoc) also resampled seeds and still favored GRPO, but a few seeds tell us little about rare bad runs.

**Why didn’t SFT move more?** It did move slightly above frozen, but its interval includes zero. SFT imitates passing answers from the frozen sampler. GRPO can also use failed answers in mixed groups to change which answers it prefers. That is one possible explanation. The experiment changed the sampler and learning rule together, so it cannot identify the cause.

**Did GRPO learn new solutions?** Its lead shrank at pass@8. If a model already sometimes gets an answer right, making that answer more likely helps most on the first try. With more tries both models have a chance to find it. Correctness scores alone cannot tell us whether the underlying strategies changed.

**Was the comparison fair after the amendment?** Both methods had equal generation budgets. Training costs could differ because they update on different groups. The team halved evaluation attempts for every arm before generating held-out answers. That reduced precision and ruled out pass@16. The [calibration gate](v2-results.md#base-calibration) used greedy generation with more room to finish, so it answers a different question.

## Sampling, weights and memory

The [sampler](../training/stages.py#L211) uses temperature 1, top_p 1 and top_k 0. This draws from the same unfiltered distribution whose log probabilities the forward pass computes. Truncating the distribution during generation would break that correspondence. Per-answer averaging gives each token weight $1/(G L_i)$ for answer length $L_i$. A long failed answer spreads its negative advantage over more tokens than a short one.

The [adapter setup](../training/stages.py#L200) adds rank-8 matrices to each query and value projection. Each projection contributes the rank times the sum of its input and output dimensions. Training checks for 540,672 trainable parameters, zero initial LoRA-B matrices and an empty optimizer. Disabling adapters recovers the reference in place. Keeping only the completion logits plus one preceding position and accumulating gradients one answer at a time limit peak memory.

The base uses FP16. Adapter weights and AdamW moments use FP32. The gradient scaler starts at 256. A nonfinite loss halts the run. After unscaling, the loop clips the gradient norm to 1 and skips the step on overflow. Rejection SFT averages the loss over passing answers only. With $b$ tokens left, the loop requests $n=\min(4,b)$ answers of at most $\min(192,\lfloor b/n\rfloor)$ tokens each. A group smaller than four consumes budget without an update.

The deferred [scaling probe](../training/stages.py) would use double-quantized NF4 weights and FP16 compute for the 1.5B model. It requests four full-length answers at the longest prompt length, exercises the reference, forward and backward passes, then checks for 12 free bytes per trainable parameter plus 256 MiB of headroom. Insufficient memory produces `aborted.json`. This experiment was not run.
