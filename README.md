# How much code does Qwen read twice?

**An extra llama.cpp checkpoint cut repeated work. How soon it saved time depended on the serving setup.** With Qwen4-35B-A3B on one RTX 5080, the default policy won all eight two-request comparisons on unchanged files. In a separate test on four files, the extra checkpoint pulled ahead on all four by the third follow-up.

On CPU alone, the extra checkpoint was ahead by the **first follow-up** across 54 synthetic files after averaging both policy orders. An edit near the end still benefited, while a middle edit cost extra time. [CPU results](docs/cpu-results.md) · [Run the study](docs/reproduce.md)

## Why the server repeats work

A coding assistant gets the same file and a new question. The prompts share 697 tokens, but the server resumes at token 193. **Why does it read 504 unchanged tokens again?**

In one [recorded trial](docs/checkpoints.md#inspect-a-matched-trace), llama.cpp saved state at tokens 13, 193 and 705. The prompts diverged before 705, so the latest usable checkpoint was 193. That left **697 − 193 = 504** unchanged tokens to process again.

The modified server saved an additional checkpoint at token 641, keeping the model, prompts and microbatch size fixed. The server then processed **56 unchanged tokens and 12 new ones**.

[See the C++ change](patches/short-tail.patch) · [Follow a trace](docs/checkpoints.md#inspect-a-matched-trace) · [Reproduce the study](docs/reproduce.md) · [Read the beginner walkthrough](docs/walkthrough.md)

![Comparison of five checkpoint policies for short questions and earlier code changes](docs/checkpoint-positions.png)

## RTX 5080 with CPU expert offload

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

## CPU-only extension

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

## Where the question came from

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
