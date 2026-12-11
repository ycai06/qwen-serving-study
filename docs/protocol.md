# Checkpoint placement experiment

## Question

When a user changes the end of a prompt, how much unchanged text must the server process again? Can we lower that cost without making an earlier edit more expensive?

The earlier [client benchmark](layout-results.md) measured a median of 517 processed tokens on three input lengths. It used an automatic device fit, 32K context, changing metadata and two router restarts. The new experiment fixes CPU/GPU placement and uses a 4K context with no request IDs. **Compare configurations within this study.** Both the workload and runtime differ from the earlier measurements.

## Predictions and counterexamples

A model with recurrent state can need a saved snapshot to resume at a previous position. In the [pinned server](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/server/server-context.cpp#L4488-L4570), the default policy tries to place checkpoints four tokens and one microbatch plus four tokens before the end. A later edit can invalidate the nearest checkpoint. With a new question of similar length we expect roughly 516, 260 and 132 processed tokens for microbatches of 512, 256 and 128, respectively. A different-length question can shift these counts.

The [C++ patch](../patches/short-tail.patch) instruments the common prefix before restoration and tests two candidate policies. All five arms run the same compiled binary. The default path uses the release's checkpoint offsets. The patch keeps token matching and [checkpoint validation](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/server/server-context.cpp#L4246-L4286) intact.

| Arm | Microbatch | Candidate offsets from the end | Hypothesis |
|---|---:|---|---|
| stock-512 | 512 | 516, 4 | Reference |
| stock-256 | 256 | 260, 4 | Less suffix work, possible prefill cost |
| stock-128 | 128 | 132, 4 | Smaller physical batches may hurt the first request |
| replace-512 | 512 | 68, 4 | Cheaper suffix reuse, fewer usable checkpoints for larger edits |
| extra-512 | 512 | 516, 68, 4 | Keep the fallback, pay for another saved state and batch boundary |

The 68-token offset is a deliberately simple choice for short edits. The runtime can also save a checkpoint at a message boundary. A requested offset is only a candidate. The published trace records the positions the server actually saved and restored.

## Workloads and grading

Two blocks use independently generated values in 48-function Python modules. Values are unique three-digit numbers sampled without replacement within each module. Each of the 23 cases runs once per arm. Arm order is seeded in block one and reversed in block two. A new process starts for each arm and block, runs one untimed warm-up, then serves cases serially. All arms see identical inputs in the same order within a block.

| Group | Cases per arm | Change between requests |
|---|---:|---|
| suffix | 8 | Same code, different question. Ask about functions at different positions. |
| medium | 6 | Edit a return value 11–20 functions from the end and switch the question to that function. |
| edit | 6 | Keep the question fixed, change its answer near the beginning, middle or end. |
| cpython | 3 | Ask a different question about the same [real library code](holdout.md). |

For every case, force a fresh prefill with caching off, then send the follow-up with caching on. For both code-edit groups also run the exact follow-up uncached. Check the stripped answer against the expected integer. Preserve formatting errors, truncated outputs and failures. An old answer after an edit warrants inspection against the uncached control. A match alone cannot establish stale state. The three library examples are exploratory. One heapq pair was also used in a release-binary preflight. These public excerpts may be familiar to the model.

## Reading the counters

- **Shared** is the common prefix length computed before checkpoint restoration.
- **Reused** is the server's cached-token count after restoration.
- **Replayed** equals shared minus reused. These unchanged tokens had to be processed again.
- **New suffix** equals total input tokens minus shared. Processed tokens equal replayed tokens plus the new suffix.

Wall time covers one local request to its completed JSON response. It includes serialization and parsing. Model loading, warm-up, log parsing and memory sampling are outside the timer. Prime cost measures a fresh prompt with a loaded model. The two-turn metric adds each prime to its follow-up. Timing uses a monotonic clock, while llama.cpp reports prompt and generation stages separately. Per-process GPU memory is sampled with nvidia-smi after each case. Host RSS is the Linux process high-water mark, including resident memory-mapped files. Checkpoint sizes come directly from the server trace. These measure different resources.

The model is quantized Qwen4-35B-A3B on one RTX 5080 with the first 27 layers' expert weights on CPU. The server has one slot, flash attention, Q8 caches, a 2048 logical batch, and an individually specified microbatch. Cross-slot RAM caching is disabled. Greedy generation has a 16-token limit, with reasoning disabled. [Configuration](../results/checkpoints/config.json) · [Weight hashes](../results/checkpoints/weights.json) · [Workload generator](../workloads.py)

This is a controlled single-machine pilot. The same items repeat across arms. The two blocks reduce simple order effects but cannot control clock speed, background desktop activity, temperature or all input differences. Short answers emphasize prefill. Longer generation and multiple simultaneous users need separate experiments.
