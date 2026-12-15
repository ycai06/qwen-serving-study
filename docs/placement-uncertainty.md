# How sensitive are two-request savings to the sampled files?

Each measurement includes the uncached first request and one follow-up. We subtract the variant’s total wall time from stock time on the same file. Positive values favor the variant. Negative values favor stock. [Full sweep](placement-results.md) · [Order design](placement-protocol.md)

| Follow-up | Policy | Median saved (ms) | 95% bootstrap interval (ms) |
|---|---|---:|---:|
| New question | extra | -402 | -454 to -369 |
| New question | shift68 | -264 | -299 to -222 |
| New question | shift32 | -40 | -93 to +8 |
| Last function edited | extra | -386 | -429 to -363 |
| Last function edited | shift68 | -234 | -262 to -179 |
| Last function edited | shift32 | -14 | -66 to +17 |
| Exact repeat | extra | -705 | -724 to -686 |
| Exact repeat | shift68 | -1382 | -1392 to -1338 |
| Exact repeat | shift32 | -1142 | -1160 to -1101 |

Intervals spanning zero include shift32 (new question) and shift32 (last function edited).

## How to read the intervals

The sweep ran 64 files in 16 consecutive cycles of four. Each cycle contains each policy order once. For each of 10,000 draws, we sampled 16 whole cycles with replacement and recomputed the median over all 64 file differences, including duplicates. We used the same draw for all nine comparisons. This preserves policy pairing, order balance and variation within cycles.

The limits are the 2.5th and 97.5th percentiles of those medians, with linear interpolation between ordered values. The point estimate is the observed median. An interval spanning zero leaves the direction uncertain.

These descriptive intervals cover three workloads selected after the run. They treat the 16 cycles as exchangeable and do not adjust for multiple comparisons. Background GPU load and timing drift can persist across cycles. The intervals cannot account for systematic bias or predict results on another machine. They describe median savings, not individual request latency.

Rebuild with `python3 placement_uncertainty.py` using seed 814207. Add `--check` to verify the saved table offline. [Generator](../placement_uncertainty.py) · [Raw trials](../results/placement/trials.jsonl)
