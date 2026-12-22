# Temper v1 · What 147,456 rollout tokens bought

This earlier study was inconclusive. See the [v2 results](v2-results.md) for the larger comparison.

The paired comparison found **no clear GRPO advantage over rejection SFT**. On 24 held-out MBPP training-pool tasks, GRPO produced 241 passing answers out of 1,152 and rejection SFT produced 251. The difference at sampled pass@1 was −0.87 percentage points (paired 95% interval −2.08 to +0.26). A small benefit or a modest disadvantage remains plausible under this task bootstrap. No equivalence margin was specified.

[Locked protocol](comparison-plan.md) · [Recomputed statistics](../study/matched/analysis.json) · [Raw answers, per-task verdicts and run plans](../study/matched/comparison.zip) · [Checksum](../study/matched/comparison.sha256) · [Replay log](../study/matched/replay-service.log)

![Paired pass curves, individual seeds and LiveCodeBench transfer](../study/matched/comparison.png)

## Sampling more answers

| Attempts | Frozen | SFT | GRPO | GRPO − SFT in pp | Paired 95% interval in pp |
|---:|---:|---:|---:|---:|---:|
| 1 | 21.18% | 21.79% | 20.92% | −0.87 | −2.08 to +0.26 |
| 4 | 37.32% | 37.38% | 36.74% | −0.64 | −3.34 to +1.79 |
| 8 | 45.07% | 44.51% | 44.23% | −0.29 | −4.35 to +3.43 |
| 16 | 52.78% | 51.39% | 51.39% | 0.00 | −5.56 to +5.56 |

For each task and seed, draw 16 completions at temperature 1 with unrestricted sampling. Given c passing answers, estimate pass@k as 1 − C(16−c,k)/C(16,k) following [Chen et al.](https://arxiv.org/abs/2107.03300). Average over the three seeds inside each problem. Subtract methods within problem and resample the 24 differences 10,000 times with seed 42. Percentile intervals capture task variability conditional on these seeds. All 3,456 attempts were retained, including one duplicate in SFT seed 42. Budget effects motivate reporting the entire curve, as discussed by [Yue et al.](https://arxiv.org/abs/2504.13837).

At k = 16 both trained methods solved 37 of 72 task-seed pairs. Aggregation hides a swap. Across seeds GRPO covered tasks 857 and 933 more often and 849 and 914 less often. The seed-level differences were +4.17, 0 and −4.17 points. The frozen arm covered 38 pairs. More attempts recovered answers for every arm. The data do not demonstrate a new capability.

## Training cost

| Seed | SFT updates | GRPO updates | SFT optimized tokens | GRPO optimized tokens | Sampled pass@1 difference in pp |
|---:|---:|---:|---:|---:|---:|
| 17 | 15 | 12 | 4,055 | 7,529 | 0.00 |
| 42 | 14 | 12 | 3,420 | 6,061 | −1.04 |
| 91 | 21 | 21 | 6,274 | 12,181 | −1.56 |

Every trained run used exactly 24,576 generated tokens. SFT optimized 13,749 of 73,728 tokens (18.6%). GRPO optimized 25,771 (35.0%). SFT discards rejected responses. GRPO uses full groups with differing rewards and skips uniform groups. Both skip partial groups. All six runs reported zero overflows. The stage timers sum to 0.136 and 0.165 GPU-hours respectively across training steps. These synchronized wall times exclude initialization, checkpoint I/O, recovery overhead and evaluation. The original seed-17 SFT failed while saving its last plot. The resumed session time omits earlier groups. The adapter reproduced exactly after a group-40 restart.

## Failure analysis

| Method | Held-out failures on tests | Syntax | Resource limit | Reached cap | Sampled evaluation tokens |
|---|---:|---:|---:|---:|---:|
| Frozen | 721 | 187 | 0 | 569 | 174,288 |
| SFT | 733 | 167 | 1 | 514 | 166,025 |
| GRPO | 730 | 180 | 1 | 556 | 171,667 |

A cap hit can overlap any verdict. Truncation still affected nearly half the sampled completions. Failures on execution tests dominated. A lower syntax count alone cannot explain semantic correctness. Each held-out task had a small original test suite. The [independent credit check](../study/matched/positive.log) re-executed each credited assertion in a fresh WASI guest. These checks cannot establish correctness beyond the tests. The training grader trusts guest output, so this extra check is necessary for the recorded positive rewards. It is insufficient for a claim about malicious programs in general.

## External greedy transfer

The frozen checkpoint solved 7/182, including 6/45 easy. Each GRPO seed solved the same seven tasks. SFT solved 7, 8 and 7, with the additional easy task abc396_a only at seed 42. All configurations solved one medium and zero hard tasks. The one frozen greedy result was reused across seeds. The seven distinct evaluations generated 1,274 programs. Sparse successes and one additional solve limit conclusions about transfer. No external multi-sample or trained HumanEval+ or MBPP+ scores were measured.

## Limits on causal interpretation

Only training rollout tokens were matched. Different answer lengths change the number of prompts encountered, and the methods update on different subsets. The internal screen excludes near duplicates under documented heuristics. Pilot task 965 resembles validation task 933. It was excluded from every final training run and pilot adapters were discarded, but indirect exposure during protocol development is possible. This study covers one small model, a narrow token budget and three seeds. A larger evaluation set would directly address the biggest source of uncertainty.
