# Where the follow-up time went

Moving the request ID behind the source file was faster in **647 of 647 pairs**. Both layouts used prompt caching and the same pair of fresh identifiers for each trial. The server spent less time processing the prompt, while generation still took about 50 ms. Exact scores totaled 641/647 for the original and 638/647 for the patch.

Each pair compares two follow-ups on the same local Qwen4-35B-A3B setup. Each layout first received an untimed request about the same file. Follow-up latency is client wall time through the complete answer, excluding the prime. Every original / patched comparison below lists the original first. Positive savings mean the patch was faster.

## Paired outcomes by file length

| Functions | Pairs | Median seconds | Median paired saving, s | Exact answers | Lost / gained |
|---:|---:|---:|---:|---:|---:|
| 48 | 210 | 1.315 / 0.792 | 0.514 | 210 / 207 | 3 / 0 |
| 96 | 222 | 1.994 / 0.789 | 1.214 | 220 / 219 | 3 / 2 |
| 192 | 215 | 3.680 / 0.759 | 2.919 | 211 / 212 | 2 / 3 |

Lost means a correct answer became incorrect. Gained is the reverse. The paired saving subtracts the patched time from the original time on each trial before taking the median.

| Functions | Timing in seconds | Min | p50 | p95 | Max |
|---:|---|---:|---:|---:|---:|
| 48 | Original | 1.186 | 1.315 | 1.406 | 1.615 |
| 48 | Patched | 0.688 | 0.792 | 0.876 | 0.943 |
| 48 | Paired saving | 0.404 | 0.514 | 0.596 | 0.689 |
| 96 | Original | 1.814 | 1.994 | 2.165 | 2.253 |
| 96 | Patched | 0.668 | 0.789 | 0.878 | 1.111 |
| 96 | Paired saving | 1.037 | 1.214 | 1.346 | 1.449 |
| 192 | Original | 3.329 | 3.680 | 3.999 | 4.457 |
| 192 | Patched | 0.661 | 0.759 | 0.820 | 0.853 |
| 192 | Paired saving | 2.641 | 2.919 | 3.218 | 3.730 |

## Server counters

The server reports tokens reused from cache and tokens processed for the current prompt. Processed tokens include both replayed context and fresh input. The log cannot distinguish them. The total input count matched within every pair. Server times exclude client overhead.

| Functions | Layout | Median reused | Processed p50 [min, max] | Prompt p50, ms | Generation p50, ms | Median output tokens |
|---:|---|---:|---:|---:|---:|---:|
| 48 | Original | 13 | 674 [669, 676] | 1218.1 | 51.6 | 3 |
| 48 | Patched | 170 | 517 [511, 523] | 739.3 | 47.3 | 3 |
| 96 | Original | 13 | 1346 [1341, 1348] | 1912.2 | 49.5 | 3 |
| 96 | Patched | 842 | 517 [511, 522] | 730.1 | 50.3 | 3 |
| 192 | Original | 13 | 2782 [2776, 2784] | 3599.1 | 50.7 | 3 |
| 192 | Patched | 2278 | 517 [509, 522] | 696.7 | 51.7 | 3 |

## How much does repetition matter?

These 647 pairs cover 46 distinct function indices and 136 file-length and index combinations. Each synthetic function returns three times its index. A shortcut can solve the task without reading the source. Longer files add distractors, while the queried functions always sit in the first 48 positions.

Each index now counts once per length. Timing uses the median of per-index median savings. Accuracy uses the mean per-index change in exact-match rate, patched minus original, in percentage points. Brackets show the middle 95% of 5,000 bootstrap estimates from resampling whole indices with replacement within each length. Repeats and both arms stay together. These ranges describe sensitivity to the sampled questions. They do not cover machine drift, new repositories or real coding accuracy. Small shifts in either direction warrant more tests.

| Functions | Indices | Repeats per index | Saving, s [95%] | Accuracy change, pp [95%] |
|---:|---:|---:|---:|---:|
| 48 | 45 | 1–10 | 0.515 [0.506, 0.524] | -1.30 [-3.33, +0.00] |
| 96 | 46 | 1–10 | 1.210 [1.181, 1.237] | -0.67 [-2.54, +0.72] |
| 192 | 45 | 1–11 | 2.901 [2.870, 2.938] | -0.16 [-2.22, +2.30] |

On the longest files, the patch led by one correct response when counting all trials. Weighting each question equally reversed the sign of that small difference. The speed advantage persisted under both summaries.

## Stability across server sessions

Row ranges follow the recorded restart history. The archive has no per-trial timestamp. The middle session contains only 18 pairs, so its medians are especially sensitive to individual requests. Each session includes both layouts.

| Session and rows | Functions | Pairs | Median seconds | Median paired saving, s | Exact answers | Lost / gained |
|---|---:|---:|---:|---:|---:|---:|
| Original 1–313 | 48 | 100 | 1.270 / 0.774 | 0.497 | 100 / 99 | 1 / 0 |
| Original 1–313 | 96 | 128 | 1.944 / 0.771 | 1.182 | 127 / 126 | 2 / 1 |
| Original 1–313 | 192 | 85 | 3.524 / 0.730 | 2.795 | 83 / 83 | 1 / 1 |
| First restart 314–331 | 48 | 9 | 1.286 / 0.787 | 0.493 | 9 / 9 | 0 / 0 |
| First restart 314–331 | 96 | 6 | 1.978 / 0.783 | 1.158 | 5 / 6 | 0 / 1 |
| First restart 314–331 | 192 | 3 | 3.596 / 0.770 | 2.861 | 3 / 3 | 0 / 0 |
| Second restart 332–647 | 48 | 101 | 1.351 / 0.822 | 0.532 | 101 / 99 | 2 / 0 |
| Second restart 332–647 | 96 | 88 | 2.061 / 0.805 | 1.254 | 88 / 87 | 1 / 0 |
| Second restart 332–647 | 192 | 127 | 3.760 / 0.772 | 2.991 | 125 / 126 | 1 / 2 |

## Every pair with a failed answer

Scoring trims whitespace and compares the entire answer with the expected integer. Reordering the ID also changes the model input, so these differences cannot isolate a cache arithmetic effect.

| Source line | Functions | Index | Expected | Original | Patched |
|---:|---:|---:|---:|---:|---:|
| 108 | 192 | 15 | 45 | 15 | 45 |
| 137 | 96 | 39 | 117 | 39 | 117 |
| 168 | 192 | 15 | 45 | 15 | 15 |
| 204 | 192 | 34 | 102 | 102 | 34 |
| 229 | 96 | 35 | 105 | 105 | 35 |
| 240 | 96 | 41 | 123 | 123 | 3 |
| 274 | 48 | 46 | 138 | 138 | 3 |
| 316 | 96 | 34 | 102 | 3 | 102 |
| 344 | 48 | 35 | 105 | 105 | 35 |
| 378 | 192 | 15 | 45 | 15 | 45 |
| 453 | 192 | 46 | 138 | 138 | 438 |
| 457 | 48 | 35 | 105 | 105 | 3 |
| 487 | 96 | 34 | 102 | 102 | 34 |
| 637 | 192 | 15 | 45 | 15 | 45 |

## Verification

Run `python3 analysis.py --check` to validate the source and compare this report with a fresh calculation. Run `python3 analysis.py` to rebuild it offline. The script checks pair completeness, unique request IDs, token counts, timings and all exact scores. It uses linear interpolation at rank (n − 1) × q for percentiles and a bootstrap seed of 3701 plus the file length in functions.

Source [layout.jsonl](../layout.jsonl) · SHA-256 `c5c4d1cc65cc5a87b3147d52be213dc9f01c1d364d45c2a495c207954b5b00bd`
