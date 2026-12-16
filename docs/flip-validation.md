# Does higher value precision help on new files?

Each policy answered the same 256 fresh prompts, once per file. Half force the answer to 100. The rest use a random value from 101 through 999. Every prompt has 96 functions and 1,381 input tokens. No request reused a saved state.

## Accuracy and latency on fresh files

A gain means only the variant answered correctly. A loss means only stock did. Exact grading compares the stripped response with the integer label. Time covers the full request, including wrong answers. Saved time is the median of stock minus variant time on each file. Positive values favor the variant.

| Target | Policy | Exact | Gains | Losses | Median (ms) | Saved (ms) |
|---|---|---:|---:|---:|---:|---:|
| 100 | stock | 128/128 | — | — | 2634.3 | — |
| 100 | extra | 127/128 | 0 | 1 | 3082.8 | -446.1 |
| 100 | v16 | 128/128 | 0 | 0 | 2631.1 | -3.6 |
| 100 | kv16 | 127/128 | 0 | 1 | 2639.1 | -4.3 |
| 101–999 | stock | 128/128 | — | — | 2632.7 | — |
| 101–999 | extra | 128/128 | 0 | 0 | 3072.7 | -442.4 |
| 101–999 | v16 | 128/128 | 0 | 0 | 2634.1 | +4.8 |
| 101–999 | kv16 | 128/128 | 0 | 0 | 2625.9 | +8.4 |
| All | stock | 256/256 | — | — | 2633.4 | — |
| All | extra | 255/256 | 0 | 1 | 3076.2 | -443.9 |
| All | v16 | 256/256 | 0 | 0 | 2632.5 | +3.0 |
| All | kv16 | 255/256 | 0 | 1 | 2632.8 | +2.9 |

## Main CUDA key and value buffer

The primary comparison changes only the value precision (v16). The extra policy adds a checkpoint 68 tokens from the end. The other policies retain stock positions. Allocation comes from the main CUDA KV buffer reported at startup. It excludes other buffers and does not measure peak GPU memory.

| Policy | Keys | Values | Main KV (MiB) | Change from stock (MiB) |
|---|---|---|---:|---:|
| stock | q8_0 | q8_0 | 42.50 | +0.00 |
| extra | q8_0 | q8_0 | 42.50 | +0.00 |
| v16 | q8_0 | f16 | 61.25 | +18.75 |
| kv16 | f16 | f16 | 80.00 | +37.50 |

## Selected failure replay

The same original prompt for `item_59()` appeared once per block. It returns 100. These 32 repetitions of one example per policy are excluded from every fresh-file estimate.

| Policy | Correct (100) | Returned 59 | Other |
|---|---:|---:|---:|
| stock | 0/32 | 32 | 0 |
| extra | 32/32 | 0 | 0 |
| v16 | 32/32 | 0 | 0 |
| kv16 | 32/32 | 0 | 0 |

## Fresh files with any wrong answer

| File | Function | Expected | Stock | Extra | v16 | kv16 |
|---|---|---:|---:|---:|---:|---:|
| heldout-011 | `item_37` | 100 | 100 | 37 | 100 | 100 |
| heldout-212 | `item_26` | 100 | 100 | 100 | 100 | 93 |

## Limits

The selected failure motivated v16. Its replay tests repeatability only. The fresh files are synthetic lookups with short answers. Their 50/50 mix does not represent production traffic. Eight files share each block and the same policy order. Background load can affect latency even with balanced orders. A perfect score on these inputs cannot establish general quality parity.

[Protocol](flip-protocol.md) · [Runner](../flip_validation.py) · [Configuration](../results/flip/validation/config.json) · [Raw rows](../results/flip/validation/rows.jsonl)
