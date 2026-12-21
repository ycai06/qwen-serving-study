# How much code does Qwen read twice?

**Processing fewer tokens made individual follow-ups faster, but the initial request could erase the gain.** I tested where llama.cpp should save Qwen4-35B-A3B’s state when a coding assistant receives the same source file again.

On a 96-function file, moving the last checkpoint from 4 to 32 tokens before the end cut processing from **516 to 32 tokens** for a new question. Across 64 files that saved a median **491 ms on the follow-up**. Including the initial request, the modified server took a median **40 ms longer** and won 26 of 64 comparisons. The 95% bootstrap interval ranged from 93 ms slower to 8 ms faster, so the total-time result is inconclusive.

[Checkpoint sweep](docs/placement-results.md) · [CPU and GPU comparison](docs/hybrid-results.md) · [Answer checks](docs/transfer-results.md) · [Reproduce](docs/reproduce.md)

## Why did a fresh request return 59 instead of 100?

Changing a batch boundary changed CUDA reduction order. With checkpoint writes suppressed and zero reuse, stock still returned `59` and the extra split returned `100`. In a separate test, changing a single first-layer value by one float32 step flipped the full answer. An opt-in CUDA patch fixed all 64 replays but lost four correct answers on 1,024 new files. I would keep the default.

[Root cause and fix](docs/answer-flip.md) · [Regression results](docs/flip-generalize.md) · [Reproduce the probes](docs/flip-reproduce.md)

## When did an extra checkpoint pay off?

I replayed the same 3,024 requests on CPU alone and on an RTX 5080 with some experts on the CPU. Each of 54 generated files was tested with seven questions, both with and without edits. Each policy ran first once per file and pattern. The chart shows the median time saved by adding a checkpoint 68 tokens from the end, including the initial request.

![Median cumulative hybrid savings for 32, 48 and 96 functions, with and without edits](docs/hybrid-crossover.svg)

On CPU alone, the extra checkpoint was ahead by the first follow-up for every file in both patterns after averaging policy orders. With GPU offload, it finished seven requests faster on **52 of 54 unchanged files** and **45 of 54 files with edits**. On the longest mixed sessions the median gain was only 0.09 seconds, and 11 of 18 files changed winners when the order reversed. I would keep the default for that workload without stronger evidence. The two runs shared a desktop with other workloads and took place on different days.

## Can we move a checkpoint instead of adding one?

The [second C++ patch](patches/placement.patch) kept the 516-token fallback and moved the four-token checkpoint. I compared four policies on 64 new files, with 13 prompt pairs per file. Each policy used the same executable and microbatch size. Times below are paired medians against stock for a new question on unchanged code. The table lists tail offsets. All payloads also include a checkpoint at token 13.

| Checkpoints from the end | Saved state per prime | Follow-up | Both requests |
|---|---:|---:|---:|
| 516, 4 (stock) | 189.3 MiB | Reference | Reference |
| 516, 68, 4 | 252.4 MiB | 312 ms faster | 402 ms slower |
| 516, 68 | 189.3 MiB | 377 ms faster | 264 ms slower |
| 516, 32 | 189.3 MiB | 491 ms faster | 40 ms slower |

Moving a checkpoint held the snapshot payload constant but made identical repeats more expensive. The 32-token policy took 631 ms longer on the repeated follow-up. The default needed to process only four tokens.

**The same line can fall on either side of a checkpoint.** When the penultimate function changed, the 32-token policy processed 516 tokens in 63 files. In file 15, changing `925` to `924` preserved two more tokens than in file 0. That reached the checkpoint at token 1,349 exactly. The server processed only 32 tokens.

[Full timing and restore tables](docs/placement-results.md) · [Paired uncertainty estimates](docs/placement-uncertainty.md) · [Protocol](docs/placement-protocol.md)

## Answer quality

All 3,024 hybrid replay requests returned the expected integer. The larger sweep exposed errors. In file 44, the expected answer after an edit was 725. Stock and the 32-token policy returned 845. The other two policies returned 725. The uncached stock control was also wrong. Its answer matched the next function’s value, while the old target value was 305. A disagreement alone cannot tell us whether cache reuse caused an error. [Individual failures](docs/placement-results.md#exact-integer-checks) · [Separate CPython tests](docs/transfer-results.md)

**A policy-dependent error appeared even without reuse.** On a fresh request for `item_59()`, the correct answer was 100. In a separate replay, stock returned 59 on all 28 attempts. Each other policy returned 100 on all 28. Each prime processed all 1,381 tokens without restoring a checkpoint. This is one selected prompt repeated under different batching conditions.

On 84 harder CPython questions, the four policies together got **53 of 336 cached answers** and **50 of 336 uncached answers** right under an integer grammar. Of 136 disagreements, 99 left both answers wrong. Even the uncached answers varied across policies on 63 of 84 questions. These low scores limit what the lookup benchmarks can tell us about coding quality. [Transfer results and limitations](docs/transfer-results.md)

## Earlier experiments

### Why the server repeats work

A coding assistant gets the same file and a new question. The prompts share 697 tokens, but the server resumes at token 193. **Why does it read 504 unchanged tokens again?**

In one [recorded trial](docs/checkpoints.md#inspect-a-matched-trace), llama.cpp saved state at tokens 13, 193 and 705. The prompts diverged before 705, so the latest usable checkpoint was 193. That left **697 − 193 = 504** unchanged tokens to process again.

The modified server saved an additional checkpoint at token 641, keeping the model, prompts and microbatch size fixed. The server then processed **56 unchanged tokens and 12 new ones**.

[See the C++ change](patches/short-tail.patch) · [Follow a trace](docs/checkpoints.md#inspect-a-matched-trace) · [Reproduce the study](docs/reproduce.md) · [Read the beginner walkthrough](docs/walkthrough.md)

![Comparison of five checkpoint policies for short questions and earlier code changes](docs/checkpoint-positions.png)

### First RTX 5080 experiment with CPU expert offload

Qwen4-35B-A3B carries a running state through parts of the model. After a change, the server can resume from a saved state that precedes the edit. The default server tries to save a checkpoint four tokens from the end and another one microbatch farther back. With a microbatch of 512, even a small change can send it 516 tokens back. [Model architecture](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview) · [Server source](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/server/server-context.cpp#L4488-L4570)

The experiment compares moving the second checkpoint closer with adding a third checkpoint. Moving it made some earlier edits costlier. Adding one kept the fallback but required an extra batch boundary and about **63 MiB per additional snapshot** according to the server trace. The study sampled GPU memory after each case and did not measure peak GPU usage.

| Median on the same eight short-question cases | Default | Extra checkpoint |
|---|---:|---:|
| First request, warm model | 1,480 ms | 1,831 ms |
| Follow-up | 784 ms | **578 ms** |
| Two requests together | **2,270 ms** | 2,425 ms |
| Input tokens processed on follow-up | 516 | 68 |
| Correct follow-ups | 8/8 | 8/8 |

Pairing the same prompts across policies, the extra checkpoint saved a median **208 ms on the follow-up** but added **164 ms across both requests**. These are medians of per-case differences. The table shows each policy’s median separately. Each case ran once per policy, and times include the complete response.

**Earlier edits changed the result.** When both the code and question changed, the extra checkpoint lost all six follow-ups despite matching the default’s median input count of 516 tokens. When the code changed the answer to the same question, it won two of six. The experiment changed both checkpoint placement and batch boundaries, so it cannot isolate how much time each contributed. [Paired results by workload](docs/checkpoints.md#does-the-extra-checkpoint-recover-its-setup-cost)

**What happens after seven requests?** In a separate run on four random modules, the median cumulative time for one initial question and six follow-ups went from **6.36 s to 5.48 s**. After two follow-ups the extra checkpoint was ahead on two of four modules. After three it led on all four and stayed ahead through six. Both policies answered all 28 questions correctly. Every turn resends the same file with a new question. These four sessions show when the initial cost was recovered for short lookups on unchanged files. The crossover could shift with different hardware, longer answers or edits.

![Cumulative savings by follow-up across four files](docs/session-savings.png)

### Correctness under edits on the hybrid setup

The runtime study covers 115 trials across five policies on a single RTX 5080 with some expert weights on the CPU. Every policy answered all 20 generated questions correctly, including 12 edited prompts checked against an uncached copy. These are the same 20 cases repeated across policies.

Each policy scored **0/3** on the more demanding CPython examples. The 16-token output cap cut off explanations. I repeated the three questions with a grammar that accepts only integers. Both the default and extra-checkpoint policies still answered all three incorrectly, even with caching disabled. Cached and uncached integers sometimes differed. For example, the default returned 23 and 31 for a question whose answer was 24. These results do not establish that caching preserves output quality.

[Full breakdown and failure cases](docs/checkpoints.md) · [Seven-turn and answer-format checks](docs/diagnostics.md) · [CPython sources and labels](docs/holdout.md)

### CPU-only extension

I ran both policies in both orders on 18 files at each of three lengths. Each session started with an uncached request and included six follow-ups. The **mixed** sessions changed a middle function on request 4 and the penultimate function on request 6. Each edit changed the correct answer to the previous question.

| Functions | Seven requests, unchanged file | Seven requests, mixed | Middle edit alone | Penultimate edit alone |
|---:|---:|---:|---:|---:|
| 32 | 24.60 s saved | 19.93 s saved | 0.40 s slower | 4.19 s saved |
| 48 | 27.62 s saved | 22.30 s saved | 0.45 s slower | 4.59 s saved |
| 96 | 28.59 s saved | 23.49 s saved | 0.22 s slower | 4.88 s saved |

Each cell is the median paired benefit or cost of the extra checkpoint after averaging both orders per file. The edit columns isolate individual requests and are exploratory.

**Why location matters.** On the 96-function files, the middle edit invalidated both tail checkpoints. Both policies processed 1,368 tokens. The penultimate edit left the extra checkpoint usable, reducing processed input from 516 to 68 tokens. Every file showed the same direction of timing change for each edit type. A [separate check on one new file](docs/cpu-results.md#what-if-the-late-edit-comes-first) reversed the edit order and found the same pattern in both policy orders.

Both policies returned the expected integer on every measured request (3,024 total, including repeats). These synthetic lookups have short answers. The CPU run and earlier hybrid run used different files and background workloads, so their timing gap cannot be attributed to hardware alone.

[Results by turn and order](docs/cpu-results.md) · [Protocol](docs/cpu-protocol.md) · [Runner](cpu_sessions.py) · [Raw CPU sessions](results/cpu/sessions.jsonl)

### Where the question came from

In a separate client experiment, changing request IDs at the start of a prompt prevented reuse of the code that followed. Moving the ID behind the code reduced median follow-up latency on the longest synthetic files from **3.68 to 0.76 seconds**. The server still processed a median of **517 tokens** at each input length. That observation motivated the runtime experiment above.

![Paired follow-up latency measurements by input length](docs/layout-latency.png)

All 647 paired follow-ups were faster with the ID last. Eight previously correct answers became wrong and five wrong answers became correct, bringing the total from 641 to 638 out of 647. The functions had a predictable relationship between names and answers. The new study randomizes values and checks edited code against uncached answers. The two studies use different serving settings and workloads, so their speedups cannot be multiplied.

[Original data](layout.jsonl) · [Paired analysis and errors](docs/layout-results.md) · [Earlier pilots](legacy/README.md)

## Check the results locally

```bash
git clone https://github.com/ycai06/qwen-serving-study.git
cd qwen-serving-study
python3 verify.py
```

Python 3.11+ and the standard library are enough to check the saved data, rebuild tables in memory, verify the prompts and labels, and run the regression tests. The [live instructions](docs/reproduce.md) include a pinned CUDA build and commands for fresh measurements.

| Review path | Files |
|---|---|
| Why these five configurations? | [Experiment design](docs/protocol.md) · [C++ diff](patches/short-tail.patch) |
| How were the requests timed? | [Runner](checkpoint_bench.py) · [Workloads](workloads.py) · [Configuration](results/checkpoints/config.json) |
| Did any answers change? | [Failure table](docs/checkpoints.md#every-failed-follow-up) · [CPython cases](docs/holdout.md) |
| What can I verify? | [Raw measurements](results/checkpoints) · [Report code](report.py) · [Regression tests](tests/test_traces.py) |

The server patch is a local research prototype for llama.cpp b12977. Source excerpts retain the [CPython license](fixtures/NOTICE.md) and [llama.cpp license](patches/llama.cpp-LICENSE). Model files are referenced by [content hash](results/checkpoints/weights.json).

## License

MIT for the code in this repository, see [LICENSE](LICENSE). The llama.cpp patches keep llama.cpp's own MIT notice ([patches/llama.cpp-LICENSE](patches/llama.cpp-LICENSE)), and CPython excerpts keep theirs ([fixtures/NOTICE.md](fixtures/NOTICE.md)).
