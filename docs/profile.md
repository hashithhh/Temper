# Where the training time went

On the RTX 4050 Laptop GPU with Torch 2.14.0+cu130, 12 GRPO groups yielded four updates. The first successful update was cold. The three subsequent successful steps had a median elapsed time of 5.538 s. Generation dominated at 4.570 s and a median 82.83% of step time. Generation alone processed 155.2 tokens/s and the full step processed 131.6 tokens/s. These medians exclude skipped updates and cannot predict total job time.

![Step times and memory](../study/profile/profile.png)

Median peak allocated memory was 1,781,858,304 bytes. Maximum warm reserved memory was 1,839,202,304 bytes. These allocator readings exclude other applications and driver overhead. Median CUDA event times were 145 ms for reference scoring, 153 ms for policy scoring, 169 ms for backward and 1.16 ms for the optimizer. Event timing differs from device utilization. Independently computed medians need not sum to the median total.

The profiled first update took 8.465 s versus 5.320 s on replay without the profiler. Task, answers, rewards, token counts and gradient norm matched. Instrumentation overhead makes the trace unsuitable as a throughput baseline. Generation is the first place to test an optimization. No speedup was measured.

Follow [reproduction steps](reproduce.md) through the profile command in a new output directory. Compare [timings](../study/profile/measurements.json), [operator table](../study/profile/operators.txt) and [summary](../study/profile/profile.json). The raw Chrome trace stays local due to size. Its SHA-256 matched the summary and it contained 271,519 kernel event entries. Timing and trace bytes vary between runs.
