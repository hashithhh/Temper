# GRPO at the whiteboard

Fix a prompt, sample a group of answers from the old policy and keep rewards fixed during differentiation. Each answer receives one scalar reward. We use TRL 0.24.0 with group scaling, token importance ratios, grpo reduction and no entropy filtering.

1. **Advantage.** Subtract the group's mean reward to measure each answer against its peers. Divide by the sample standard deviation (sum of squared deviations divided by G−1, then square root) plus 0.0001 to make the scale comparable. A constant group has zero advantage. If all tests fail, increasing the learning rate cannot recover a missing reward gradient.
2. **Ratio.** At each generated token the new probability divided by the sampling probability is exp(new log probability − old log probability). Multiplying by the advantage adjusts the sampled contribution as the policy moves. The old values must be detached.
3. **Clipping.** Take the smaller of ratio × advantage and clamp(ratio, 1−ε, 1+ε) × advantage. For positive advantages this caps the incentive to increase probability above the upper limit. For negative ones it blocks further incentive to decrease probability below the lower limit. A single fresh on-policy step starts at ratio one. The fixed tests deliberately use unequal log probabilities to exercise clipping.
4. **Reference penalty.** Let d = log(reference) − log(current). The estimator exp(d) − d − 1 is nonnegative by convexity. Under the current policy the expected ratio is one, leaving the expected negative d, or KL(current || reference). Samples from an older policy need not have this exact expectation. Add beta times this penalty to the negative clipped objective. The frozen reference discourages drift while the old policy defines the importance ratio.
5. **Mask and reduce.** Sum losses only over generated tokens through EOS, divide by each answer's valid length, then average over answers. A global token average would give long answers more weight.

The test runs the installed TRL normalization statements and calls its loss function on synthetic token log probabilities with a stub for generation. It compares loss and gradients with and without KL. It does not compare full optimizer trajectories.

Sources: [DeepSeekMath](https://arxiv.org/abs/2402.03300) and [TRL source](https://github.com/huggingface/trl/blob/v0.24.0/trl/trainer/grpo_trainer.py).
