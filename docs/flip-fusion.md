# Can CUDA dispatch choices change the first digit?

Stock answered `59` with normal dispatch. Skipping all fusion attempts changed its answer to `100`. Skipping one starting operation at a time also produced the correct answer, `100`, for `MUL`, `RMS_NORM`, `SOFT_MAX`. The extra split gave `100` in 10 of 10 conditions.

These are 40 requests for **one selected prompt**. A new process ran a warm-up and two greedy requests for each condition and schedule. Both requests agreed on the answer and both logged scores in every process. The responses had zero cached tokens, no checkpoint writes or restores and 1,381 input tokens. Stock used batches of 13, 852, 512 and 4. Extra divided the 512-token batch into 448 and 64.

## First-token decisions

The gap is the raw logit for digit 1 minus the logit for digit 5 before sampling. Positive values favor the first digit of 100. These two logits alone do not describe the whole vocabulary.

| Bypassed start operation | Stock answer | Stock gap | Extra answer | Extra gap |
|---|---:|---:|---:|---:|
| `baseline` | 59 | -1.59716 | 100 | +2.44915 |
| `ALL` | 100 | +4.49225 | 100 | +1.87845 |
| `GATED_DELTA_NET` | 59 | -1.59716 | 100 | +2.44915 |
| `MUL` | 100 | +1.87115 | 100 | +3.78453 |
| `MUL_MAT` | 59 | -1.59716 | 100 | +2.44915 |
| `MUL_MAT_ID` | 59 | -1.25476 | 100 | +2.25738 |
| `RMS_NORM` | 100 | +2.92125 | 100 | +3.24814 |
| `SOFT_MAX` | 100 | +5.45047 | 100 | +4.62154 |
| `SSM_CONV` | 59 | -1.59716 | 100 | +2.44915 |
| `UNARY` | 59 | -1.59716 | 100 | +2.44915 |

## What the counters measure

Skipped counts host decisions where the probe bypassed a fusion attempt. Some would have failed to match even with normal dispatch. Fused counts successful matches across all start operations. Each row counts a process once, including warm-up and graph capture. Replaying a captured CUDA graph does not rerun the host matching logic. These counts cannot measure kernel launches or per-request work.

| Bypassed start operation | Stock skipped | Stock fused | Extra skipped | Extra fused |
|---|---:|---:|---:|---:|
| `baseline` | 0 | 7,897 | 0 | 8,641 |
| `ALL` | 57,689 | 0 | 63,565 | 0 |
| `GATED_DELTA_NET` | 600 | 7,297 | 660 | 7,981 |
| `MUL` | 2,516 | 7,897 | 2,798 | 8,641 |
| `MUL_MAT` | 10,792 | 7,692 | 11,884 | 8,436 |
| `MUL_MAT_ID` | 1,236 | 7,647 | 1,470 | 8,367 |
| `RMS_NORM` | 4,188 | 3,709 | 4,612 | 4,029 |
| `SOFT_MAX` | 778 | 7,119 | 856 | 7,785 |
| `SSM_CONV` | 600 | 7,297 | 660 | 7,981 |
| `UNARY` | 5,988 | 7,399 | 6,588 | 8,123 |

## Interpretation

The probe bypasses the CUDA matcher by the **first operation** of a candidate group. This can expose other fusion opportunities downstream. It leaves allocation dependencies and graph-level fused operations in place. The separate [global fusion control](flip-controls.md) also disables the backend pass that adds allocation dependencies and can reorder nodes.

For example, stock recorded 778 successful matches starting with `MUL` at baseline. When `MUL` was skipped, 778 matches starting with `ADD` appeared. The counters cover generation as well as prefill, and the answers have different lengths.

The result shows sensitivity to dispatch choices on this build. It does not isolate one kernel, prove a rounding mechanism or establish a general accuracy benefit.

[Probe patch](../patches/fusion-probe.patch) · [Collector](../flip_fusion.py) · [Configuration](../results/flip/fusion/config.json) · [Responses and counters](../results/flip/fusion/rows.jsonl)
