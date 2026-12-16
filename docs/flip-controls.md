# Which changes affect the first digit of item_59?

All 132 requests used the same 1,381-token prompt. The expected answer was `100`. Each condition used a fresh server, one warm-up, then an uncached plain request and an uncached request with API scores. No request restored a checkpoint. These are repeated measurements of one selected failure.

The gap is the raw first-token logit of `1` (ID 16) minus that of `5` (ID 20). Positive values favor `1` over `5`. Other tokens can still win. Δ is the scored gap minus the plain gap. Batch sizes cover only the prompt and describe server decode calls, which can be subdivided into smaller physical batches.

Answers differed in 0 of 66 plain and scored pairs. Both digits appeared in the API top ten for 66 of 66 scored requests. In those requests, subtracting their log probabilities reproduced the raw gap within 0.0001. Plain always ran first, so a difference alone cannot identify a logging effect.

## Checkpoint writes

Normal writes checkpoints. No-write preserves the same batch boundaries while suppressing checkpoint creation. No-checkpoints disables both the writes and the checkpoint-driven boundaries.

| Condition | Policy | Prompt batches | Plain | Plain gap | Scored | Scored gap | Δ |
|---|---|---|---:|---:|---:|---:|---:|
| normal | stock | 13 + 852 + 512 + 4 | `59` | -1.59716 | `59` | -1.59716 | +0.00000 |
| no-write | stock | 13 + 852 + 512 + 4 | `59` | -1.59716 | `59` | -1.59716 | +0.00000 |
| normal | extra | 13 + 852 + 448 + 64 + 4 | `100` | +2.44915 | `100` | +2.44915 | +0.00000 |
| no-write | extra | 13 + 852 + 448 + 64 + 4 | `100` | +2.44915 | `100` | +2.44915 | +0.00000 |
| normal | shift68 | 13 + 852 + 448 + 68 | `100` | +4.11608 | `100` | +4.11608 | +0.00000 |
| no-write | shift68 | 13 + 852 + 448 + 68 | `100` | +4.11608 | `100` | +4.11608 | +0.00000 |
| normal | shift32 | 13 + 852 + 484 + 32 | `100` | +1.52241 | `100` | +1.52241 | +0.00000 |
| no-write | shift32 | 13 + 852 + 484 + 32 | `100` | +1.52241 | `100` | +1.52241 | +0.00000 |
| no-checkpoints | stock | 1381 | `100` | +3.53029 | `100` | +3.53029 | +0.00000 |
| no-checkpoints | extra | 1381 | `100` | +3.53029 | `100` | +3.53029 | +0.00000 |

## Device, fusion and attention

Precision labels give key cache type, value cache type and flash attention setting, in that order. The normal hybrid run uses Q8_0 for both caches with flash attention on. Fusion-off requests disabled CUDA fusion. CPU runs disable GPU offload. These settings can affect computation within a single fresh prompt.

| Condition | Policy | Prompt batches | Plain | Plain gap | Scored | Scored gap | Δ |
|---|---|---|---:|---:|---:|---:|---:|
| fusion-off | stock | 13 + 852 + 512 + 4 | `100` | +4.49225 | `100` | +4.49225 | +0.00000 |
| f16-q8_0-on | stock | 13 + 852 + 512 + 4 | `100` | +1.29924 | `100` | +1.29924 | +0.00000 |
| q8_0-f16-on | stock | 13 + 852 + 512 + 4 | `100` | +4.85273 | `100` | +4.85273 | +0.00000 |
| f16-f16-on | stock | 13 + 852 + 512 + 4 | `100` | +3.63933 | `100` | +3.63933 | +0.00000 |
| f16-f16-off | stock | 13 + 852 + 512 + 4 | `100` | +0.18370 | `100` | +0.18370 | +0.00000 |
| cpu | stock | 13 + 852 + 512 + 4 | `100` | +2.83797 | `100` | +2.83797 | +0.00000 |
| fusion-off | extra | 13 + 852 + 448 + 64 + 4 | `100` | +1.87845 | `100` | +1.87845 | +0.00000 |
| f16-q8_0-on | extra | 13 + 852 + 448 + 64 + 4 | `100` | +4.62799 | `100` | +4.62799 | +0.00000 |
| q8_0-f16-on | extra | 13 + 852 + 448 + 64 + 4 | `100` | +2.25390 | `100` | +2.25390 | +0.00000 |
| f16-f16-on | extra | 13 + 852 + 448 + 64 + 4 | `100` | +5.55792 | `100` | +5.55792 | +0.00000 |
| f16-f16-off | extra | 13 + 852 + 448 + 64 + 4 | `100` | +1.65290 | `100` | +1.65290 | +0.00000 |
| cpu | extra | 13 + 852 + 448 + 64 + 4 | `100` | +5.55764 | `100` | +5.55764 | +0.00000 |

## Additional split

Each split adds a boundary to the stock schedule with writes suppressed. The number counts tokens from the end of the prompt. Across the tested offsets, plain answers were `100` (38), `59` (6) and scored answers were `100` (38), `59` (6). These offsets are a selected grid.

| Condition | Policy | Prompt batches | Plain | Plain gap | Scored | Scored gap | Δ |
|---|---|---|---:|---:|---:|---:|---:|
| split-5 | stock | 13 + 852 + 511 + 1 + 4 | `100` | +1.99451 | `100` | +1.99451 | +0.00000 |
| split-6 | stock | 13 + 852 + 510 + 2 + 4 | `59` | -3.49911 | `59` | -3.49911 | +0.00000 |
| split-7 | stock | 13 + 852 + 509 + 3 + 4 | `59` | -2.63196 | `59` | -2.63196 | +0.00000 |
| split-8 | stock | 13 + 852 + 508 + 4 + 4 | `100` | +1.75488 | `100` | +1.75488 | +0.00000 |
| split-12 | stock | 13 + 852 + 504 + 8 + 4 | `59` | -0.79448 | `59` | -0.79448 | +0.00000 |
| split-16 | stock | 13 + 852 + 500 + 12 + 4 | `100` | +0.59838 | `100` | +0.59838 | +0.00000 |
| split-20 | stock | 13 + 852 + 496 + 16 + 4 | `100` | +0.28585 | `100` | +0.28585 | +0.00000 |
| split-24 | stock | 13 + 852 + 492 + 20 + 4 | `100` | +2.72708 | `100` | +2.72708 | +0.00000 |
| split-28 | stock | 13 + 852 + 488 + 24 + 4 | `100` | +4.36433 | `100` | +4.36433 | +0.00000 |
| split-32 | stock | 13 + 852 + 484 + 28 + 4 | `100` | +4.29146 | `100` | +4.29146 | +0.00000 |
| split-36 | stock | 13 + 852 + 480 + 32 + 4 | `100` | +0.98462 | `100` | +0.98462 | +0.00000 |
| split-40 | stock | 13 + 852 + 476 + 36 + 4 | `100` | +6.31061 | `100` | +6.31061 | +0.00000 |
| split-48 | stock | 13 + 852 + 468 + 44 + 4 | `100` | +2.03176 | `100` | +2.03176 | +0.00000 |
| split-56 | stock | 13 + 852 + 460 + 52 + 4 | `100` | +3.12150 | `100` | +3.12150 | +0.00000 |
| split-60 | stock | 13 + 852 + 456 + 56 + 4 | `100` | +2.50619 | `100` | +2.50619 | +0.00000 |
| split-63 | stock | 13 + 852 + 453 + 59 + 4 | `100` | +0.66208 | `100` | +0.66208 | +0.00000 |
| split-64 | stock | 13 + 852 + 452 + 60 + 4 | `59` | -1.35936 | `59` | -1.35936 | +0.00000 |
| split-65 | stock | 13 + 852 + 451 + 61 + 4 | `100` | +1.34070 | `100` | +1.34070 | +0.00000 |
| split-66 | stock | 13 + 852 + 450 + 62 + 4 | `100` | +3.10028 | `100` | +3.10028 | +0.00000 |
| split-67 | stock | 13 + 852 + 449 + 63 + 4 | `100` | +0.70645 | `100` | +0.70645 | +0.00000 |
| split-68 | stock | 13 + 852 + 448 + 64 + 4 | `100` | +2.44915 | `100` | +2.44915 | +0.00000 |
| split-69 | stock | 13 + 852 + 447 + 65 + 4 | `100` | +1.01125 | `100` | +1.01125 | +0.00000 |
| split-70 | stock | 13 + 852 + 446 + 66 + 4 | `100` | +1.85730 | `100` | +1.85730 | +0.00000 |
| split-71 | stock | 13 + 852 + 445 + 67 + 4 | `100` | +1.34247 | `100` | +1.34247 | +0.00000 |
| split-72 | stock | 13 + 852 + 444 + 68 + 4 | `100` | +2.53673 | `100` | +2.53673 | +0.00000 |
| split-76 | stock | 13 + 852 + 440 + 72 + 4 | `100` | +2.51471 | `100` | +2.51471 | +0.00000 |
| split-80 | stock | 13 + 852 + 436 + 76 + 4 | `100` | +0.60772 | `100` | +0.60772 | +0.00000 |
| split-96 | stock | 13 + 852 + 420 + 92 + 4 | `59` | -0.23002 | `59` | -0.23002 | +0.00000 |
| split-112 | stock | 13 + 852 + 404 + 108 + 4 | `59` | -1.09541 | `59` | -1.09541 | +0.00000 |
| split-128 | stock | 13 + 852 + 388 + 124 + 4 | `100` | +2.11633 | `100` | +2.11633 | +0.00000 |
| split-132 | stock | 13 + 852 + 384 + 128 + 4 | `100` | +2.73756 | `100` | +2.73756 | +0.00000 |
| split-160 | stock | 13 + 852 + 356 + 156 + 4 | `100` | +2.28759 | `100` | +2.28759 | +0.00000 |
| split-192 | stock | 13 + 852 + 324 + 188 + 4 | `100` | +3.09842 | `100` | +3.09842 | +0.00000 |
| split-224 | stock | 13 + 852 + 292 + 220 + 4 | `100` | +1.05737 | `100` | +1.05737 | +0.00000 |
| split-256 | stock | 13 + 852 + 260 + 252 + 4 | `100` | +2.03567 | `100` | +2.03567 | +0.00000 |
| split-260 | stock | 13 + 852 + 256 + 256 + 4 | `100` | +0.15091 | `100` | +0.15091 | +0.00000 |
| split-320 | stock | 13 + 852 + 196 + 316 + 4 | `100` | +1.04594 | `100` | +1.04594 | +0.00000 |
| split-384 | stock | 13 + 852 + 132 + 380 + 4 | `100` | +2.72394 | `100` | +2.72394 | +0.00000 |
| split-448 | stock | 13 + 852 + 68 + 444 + 4 | `100` | +3.97105 | `100` | +3.97105 | +0.00000 |
| split-480 | stock | 13 + 852 + 36 + 476 + 4 | `100` | +2.95908 | `100` | +2.95908 | +0.00000 |
| split-496 | stock | 13 + 852 + 20 + 492 + 4 | `100` | +2.38395 | `100` | +2.38395 | +0.00000 |
| split-508 | stock | 13 + 852 + 8 + 504 + 4 | `100` | +3.04419 | `100` | +3.04419 | +0.00000 |
| split-512 | stock | 13 + 852 + 4 + 508 + 4 | `100` | +1.57603 | `100` | +1.57603 | +0.00000 |
| split-515 | stock | 13 + 852 + 1 + 511 + 4 | `100` | +2.61575 | `100` | +2.61575 | +0.00000 |
