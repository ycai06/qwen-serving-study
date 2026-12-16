# Does changing CUDA reduction order help on new files?

Each policy saw **1,024 distinct fresh files** in 64 complete blocks (16 balanced cycles, target 64 blocks). Each process answered 16 new lookups, one selected replay and three library tasks with three requests each. The same inputs and request order were used across policies within a block.

Stock uses Q8_0 keys and values. Whole requests one block per output tile on the patched CUDA Stream-K path. V16 changes only values to F16. Both combines those changes. All policies keep stock checkpointing and use the same patched binary.

## Fresh lookup accuracy and latency

Each 96-function prompt has 1,381 tokens and no reused state. Each group crosses ordered or permuted names with an answer fixed at 100 or sampled from 101–999. Exact means the stripped answer matches the label. Gains count cases only the variant got right and losses count cases only stock got right. Times include wrong answers and cover the entire request. Saved time is the median of paired stock minus variant times. Positive values favor the variant.

| Group | Policy | Exact | Gains | Losses | Median ms | Saved ms |
|---|---|---:|---:|---:|---:|---:|
| All | stock | 1023/1024 | — | — | 2814.3 | — |
| All | whole | 1019/1024 | 0 | 4 | 2848.2 | -33.3 |
| All | v16 | 1022/1024 | 0 | 1 | 2814.0 | -1.1 |
| All | both | 1022/1024 | 1 | 2 | 2856.6 | -37.9 |
| ordered-100 | stock | 256/256 | — | — | 2808.6 | — |
| ordered-100 | whole | 255/256 | 0 | 1 | 2846.5 | -41.2 |
| ordered-100 | v16 | 256/256 | 0 | 0 | 2810.7 | -0.6 |
| ordered-100 | both | 256/256 | 0 | 0 | 2854.3 | -42.3 |
| ordered-random | stock | 256/256 | — | — | 2809.8 | — |
| ordered-random | whole | 254/256 | 0 | 2 | 2851.9 | -30.6 |
| ordered-random | v16 | 255/256 | 0 | 1 | 2811.7 | -7.6 |
| ordered-random | both | 254/256 | 0 | 2 | 2856.3 | -40.2 |
| permuted-100 | stock | 255/256 | — | — | 2817.2 | — |
| permuted-100 | whole | 255/256 | 0 | 0 | 2857.2 | -43.4 |
| permuted-100 | v16 | 255/256 | 0 | 0 | 2819.3 | +4.8 |
| permuted-100 | both | 256/256 | 1 | 0 | 2865.0 | -48.4 |
| permuted-random | stock | 256/256 | — | — | 2821.5 | — |
| permuted-random | whole | 255/256 | 0 | 1 | 2838.1 | -17.9 |
| permuted-random | v16 | 256/256 | 0 | 0 | 2813.8 | -2.4 |
| permuted-random | both | 256/256 | 0 | 0 | 2849.3 | -29.5 |

## What do wrong answers match?

Suffix means the number in the queried function name. Position is the zero-based definition index. Both are two digits. They coincide in ordered files and always differ in permuted files. The four categories partition the errors. A match alone cannot establish how the model produced the answer.

| Group | Policy | Wrong | Both | Suffix only | Position only | Neither |
|---|---|---:|---:|---:|---:|---:|
| ordered-100 | stock | 0 | 0 | 0 | 0 | 0 |
| ordered-100 | whole | 1 | 1 | 0 | 0 | 0 |
| ordered-100 | v16 | 0 | 0 | 0 | 0 | 0 |
| ordered-100 | both | 0 | 0 | 0 | 0 | 0 |
| ordered-random | stock | 0 | 0 | 0 | 0 | 0 |
| ordered-random | whole | 2 | 1 | 0 | 0 | 1 |
| ordered-random | v16 | 1 | 0 | 0 | 0 | 1 |
| ordered-random | both | 2 | 1 | 0 | 0 | 1 |
| permuted-100 | stock | 1 | 0 | 1 | 0 | 0 |
| permuted-100 | whole | 1 | 0 | 1 | 0 | 0 |
| permuted-100 | v16 | 1 | 0 | 1 | 0 | 0 |
| permuted-100 | both | 0 | 0 | 0 | 0 | 0 |
| permuted-random | stock | 0 | 0 | 0 | 0 | 0 |
| permuted-random | whole | 1 | 0 | 1 | 0 | 0 |
| permuted-random | v16 | 0 | 0 | 0 | 0 | 0 |
| permuted-random | both | 0 | 0 | 0 | 0 | 0 |

## Selected original

Each policy answered one identical prompt 64 times. The correct answer for `item_59()` is 100. The replay is excluded from the fresh-file estimates.

| Policy | Correct | Returned 59 | Other |
|---|---:|---:|---:|
| stock | 0/64 | 64 | 0 |
| whole | 64/64 | 0 | 0 |
| v16 | 64/64 | 0 | 0 |
| both | 64/64 | 0 | 0 |

## CPython paired controls

Each policy saw 192 pairs from three repeating source excerpts, with 191 distinct follow-up prompts. The cached follow-up reuses a prime. The uncached control asks the same question with the same integer grammar. Control order is counterbalanced. Counts include repeated prompts. The aggregate comparisons below pair policies against stock within each request stage. Times exclude the prime.

| Group | Policy | Exact | Gains | Losses | Median ms | Saved ms |
|---|---|---:|---:|---:|---:|---:|
| Cached | stock | 32/192 | — | — | 1403.2 | — |
| Cached | whole | 32/192 | 13 | 13 | 1416.2 | -12.3 |
| Cached | v16 | 25/192 | 11 | 18 | 1405.9 | -4.9 |
| Cached | both | 27/192 | 13 | 18 | 1405.3 | -10.0 |
| Control | stock | 31/192 | — | — | 2187.2 | — |
| Control | whole | 36/192 | 17 | 12 | 2213.6 | -14.9 |
| Control | v16 | 32/192 | 14 | 13 | 2188.5 | +12.5 |
| Control | both | 27/192 | 11 | 15 | 2221.6 | -10.3 |

Within each policy, changed counts unequal stripped answers. Helped counts only cached correct and hurt counts only control correct. Two different wrong answers also count as changed. Prime accuracy is reported separately.

| Source | Policy | Prime | Cached | Control | Changed | Helped | Hurt |
|---|---|---:|---:|---:|---:|---:|---:|
| All | stock | 34/192 | 32/192 | 31/192 | 76 | 8 | 7 |
| All | whole | 23/192 | 32/192 | 36/192 | 86 | 7 | 11 |
| All | v16 | 24/192 | 25/192 | 32/192 | 77 | 5 | 12 |
| All | both | 25/192 | 27/192 | 27/192 | 72 | 7 | 7 |
| statistics | stock | 11/64 | 11/64 | 12/64 | 25 | 2 | 3 |
| statistics | whole | 7/64 | 9/64 | 12/64 | 23 | 0 | 3 |
| statistics | v16 | 12/64 | 12/64 | 13/64 | 21 | 3 | 4 |
| statistics | both | 11/64 | 13/64 | 14/64 | 24 | 2 | 3 |
| heapq | stock | 12/64 | 12/64 | 10/64 | 21 | 4 | 2 |
| heapq | whole | 8/64 | 15/64 | 14/64 | 30 | 5 | 4 |
| heapq | v16 | 7/64 | 6/64 | 8/64 | 25 | 1 | 3 |
| heapq | both | 6/64 | 4/64 | 4/64 | 20 | 1 | 1 |
| textwrap | stock | 11/64 | 9/64 | 9/64 | 30 | 2 | 2 |
| textwrap | whole | 8/64 | 8/64 | 10/64 | 33 | 2 | 4 |
| textwrap | v16 | 5/64 | 7/64 | 11/64 | 31 | 1 | 5 |
| textwrap | both | 8/64 | 10/64 | 9/64 | 28 | 4 | 3 |

## Limits

The selected failure informed both interventions. The balanced synthetic mix does not estimate production accuracy. Requests in a block share order and machine conditions. Load can affect latency. Repeating library excerpts and the original cannot establish general quality. The earlier precision study used a different build and different files. Its results are excluded here.

[Protocol](flip-protocol.md) · [Runner](../flip_generalize.py) · [Configuration](../results/flip/generalize/config.json) · [Raw rows](../results/flip/generalize/rows.jsonl)
