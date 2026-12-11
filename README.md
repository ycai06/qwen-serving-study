# How much code does Qwen read twice?

A coding assistant gets the same file and a new question. The prompts share 697 tokens, but the server resumes at token 193. **Why does it read 504 unchanged tokens again?**

The answer lies in how llama.cpp saves and restores model state. In a matched example, a small C++ change let the server resume at token 641. That left **56 repeated tokens and 12 new ones**. The same model, prompt, and physical batch size ran on both sides.

[See the C++ change](patches/short-tail.patch) · [Follow a trace](docs/checkpoints.md#inspect-a-matched-trace) · [Reproduce the study](docs/reproduce.md) · [Read the beginner walkthrough](docs/walkthrough.md)

![Comparison of five checkpoint policies for short questions and earlier code changes](docs/checkpoint-positions.png)

## The tradeoff

Qwen4-35B-A3B carries a running state through parts of the model. After a change, the server can resume from a saved state that precedes the edit. The default server tries to save a checkpoint four tokens from the end and another one microbatch farther back. With a batch of 512, even a small change can send it 516 tokens back. [Model architecture](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview) · [Server source](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/server/server-context.cpp#L4488-L4570)

The experiment compares moving the second checkpoint closer with adding a third checkpoint. Moving it made some earlier edits costlier. Adding one kept the fallback but required an extra batch boundary and about **63 MiB of saved state**.

| Median on the same eight short-question cases | Default | Extra checkpoint |
|---|---:|---:|
| First request, warm model | 1,480 ms | 1,831 ms |
| Follow-up | 784 ms | **578 ms** |
| Two requests together | **2,270 ms** | 2,425 ms |
| Input tokens processed on follow-up | 516 | 68 |
| Correct follow-ups | 8/8 | 8/8 |

The extra checkpoint won all eight follow-ups, but the cost of saving state outweighed the gain in the median two-request session. On six earlier code edits with a new question, it retained the original fallback position yet slowed median follow-ups from **807 to 1,161 ms**. The additional split can cost time even when both policies process the same number of tokens.

**What happens after seven requests?** In a separate run on four random modules, the median cumulative time for one initial question and six follow-ups went from **6.36 s to 5.48 s**. By the third follow-up the extra checkpoint was ahead on all four modules. Both policies answered all 28 questions correctly. Every turn resends the same file with a new question. This test measures repeated source lookup with short answers.

![Cumulative savings by follow-up across four files](docs/session-savings.png)

### Correctness under edits

The runtime study covers 115 trials across five policies on a single RTX 5080 with some expert weights on the CPU. Every policy answered all 20 generated questions correctly, including 12 edited prompts checked against an uncached copy. These are the same 20 cases repeated across policies.

Each policy scored **0/3** on the more demanding CPython examples. The 16-token output cap cut off explanations. I repeated the three questions with a grammar that accepts only integers. Both the default and extra-checkpoint policies still answered all three incorrectly, even with caching disabled. This small check limits the claim to server behavior on the measured requests.

[Full breakdown and failure cases](docs/checkpoints.md) · [Seven-turn and answer-format checks](docs/diagnostics.md) · [CPython sources and labels](docs/holdout.md)

## Where the question came from

In a separate client experiment, changing request IDs at the start of a prompt prevented reuse of the code that followed. Moving the ID behind the code reduced median follow-up latency on the longest synthetic files from **3.68 to 0.76 seconds**. The server still processed a median of **517 tokens** at each input length. That observation motivated the runtime experiment above.

![Paired follow-up latency measurements by input length](docs/layout-latency.png)

All 647 paired follow-ups were faster with the ID last. Exact answers fell from 641 to 638. The functions had a predictable relationship between names and answers. The new study randomizes values and checks edited code against uncached answers. The two studies use different serving settings and workloads, so their speedups cannot be multiplied.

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
