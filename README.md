# How much code does Qwen read twice?

An inference experiment on Qwen4-35B-A3B and one RTX 5080. A coding assistant sends a source file twice with a new request ID and a new question. Putting the ID after the code makes the common prefix longer and lets llama.cpp reuse more work.

| Functions | Pairs | Median latency, ID first → last | Exact answers, ID first → last |
|---:|---:|---:|---:|
| 48 | 210 | 1.315 → 0.792 s | 210 → 207 |
| 96 | 222 | 1.994 → 0.789 s | 220 → 219 |
| 192 | 215 | 3.680 → 0.759 s | 211 → 212 |

Both layouts enabled caching. Across 647 comparisons the revised layout was faster in every pair, with three fewer exact answers overall. The synthetic questions repeat 46 indices and their answers follow a predictable pattern. The timing data exposed a puzzle. **Why did the faster layout still process a median of 517 tokens at all three input lengths?**

[Read the walkthrough](docs/walkthrough.md) · [Inspect the analysis](docs/layout-results.md) · [Browse the original pilots](legacy/README.md)

## Verify offline

Use Python 3.11 or newer. Both commands use the standard library and the [saved measurements](layout.jsonl).

```bash
python3 analysis.py --check
python3 layout_bench.py --replay-archive --dry-run
```

To run 12 new pairs against a local llama.cpp server with the Qwen model alias, use `python3 layout_bench.py --pairs 12`. Use `--help` for server and output options. Results go into a new directory under `runs/`.
