# One adjacent change in a projection replacement experiment

With the first 26,631 float32 values replaced, the model began with `5`. Replacing one more value produced `1`. That value is at prompt position 13, channel 7 of `linear_attn_out-0` (1.35324788 → 1.35324812). Indices start at zero.

All requests used the stock batch schedule 13 + 852 + 512 + 4 on the same uncached prompt. The donor was the stock one-tile MMQ capture. Each request replaced the entire first-layer projection, taking the specified interval from the donor and every other value from the captured stock baseline. Generation stopped after one token. The expected integer was `100`. The gap is the raw logit for `1` minus that for `5`.

## Direct replacements on the baseline

| Donor interval | First token | Gap |
|---|---:|---:|
| None | `5` | -1.59716 |
| Prompt positions 13–524 | `1` | +3.47113 |
| Prompt positions 865–1,376 | `1` | +3.18869 |
| Prompt positions 0–1,380 | `1` | +2.70500 |
| Only scalar 26,631 | `1` | +3.08225 |
| Only position 13 (all 2,048 channels) | `1` | +3.30606 |

Replacing only that scalar changed the baseline token. Replacing its entire position changed it. These direct tests leave earlier values at baseline. The adjacent comparison below uses the donor prefix in both requests.

## Adjacent prefix checks

Starting with zero and 2,828,288 donor values, the search tested 22 midpoints in flat position-major order. It moved the lower bound when the first token matched baseline and the upper bound otherwise. The final bounds were retested in high, low, low, high order.

| Donor prefix length | First token | Gap |
|---:|---:|---:|
| 26,632 | `1` | +3.08225 |
| 26,631 | `5` | -1.59716 |
| 26,631 | `5` | -1.59716 |
| 26,632 | `1` | +3.08225 |

This search finds one adjacent transition along a chosen sequence of synthetic states. It does not assume a monotonic response or establish the earliest or only transition. A change in the first digit cannot establish the full answer. The archived checks replay the decisions and compare repeated tensor hashes. Reconstructing the intermediate tensors and checking both scalar values requires the original local MMQ captures.
