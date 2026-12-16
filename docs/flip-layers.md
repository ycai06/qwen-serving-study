# Where do the two prefill schedules diverge?

One fresh request asks for the return value of item_59. Both runs process the same 1,381 tokens with checkpoint writes and prompt reuse disabled. Stock processes a 512-token segment in one pass. Extra divides it into 448 and 64. Both process the same final four tokens together. [Protocol](flip-protocol.md) · [Summary](../results/flip/layers/summary.json)

| Schedule | Answer | First logit for 1 | First logit for 5 | Difference (1 − 5) |
|---|---:|---:|---:|---:|
| stock | 59 | 22.36243 | 23.95959 | -1.59716 |
| extra | 100 | 23.43055 | 20.98140 | +2.44915 |

The answers and both logged scores match the [no-write controls](flip-controls.md) without the capture callback at recorded precision. Recording intermediate tensors can still affect execution. These comparisons locate differences in this one example and cannot identify the kernel or operation that caused the answer to change.

## Layer outputs and router scores

Layers and token positions start at zero. The first 865 tokens have identical batch boundaries. Stock and extra then use different batch shapes from index 865, even before the extra boundary at 1,313. A change there does not imply attention to future tokens.

First is the earliest prompt position with any unequal float32 component. Changed counts such positions. RMS is the root mean square difference across all prompt positions and components, calculated in float64. Last RMS uses only position 1,380, which predicts the first answer token. Layer outputs have 8,192 components and router scores have 256. Their scales differ. A dash means no observed difference.

| Layer | Output first | Changed | RMS | Last RMS | Router first | Changed | RMS | Last RMS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 977 | 160 | 5.501e-06 | 0 | 977 | 147 | 0.0001074 | 0 |
| 1 | 865 | 516 | 5.777e-05 | 5.301e-05 | 865 | 516 | 0.002013 | 0.004495 |
| 2 | 865 | 516 | 0.0001483 | 0.0001317 | 865 | 516 | 0.004498 | 0.008169 |
| 3 | 865 | 516 | 0.0002142 | 0.0002572 | 865 | 516 | 0.006615 | 0.004275 |
| 4 | 865 | 516 | 0.0002891 | 0.0002745 | 865 | 516 | 0.006189 | 0.00552 |
| 5 | 865 | 516 | 0.0004062 | 0.0003416 | 865 | 516 | 0.006588 | 0.003557 |
| 6 | 865 | 516 | 0.0004872 | 0.0005069 | 865 | 516 | 0.009901 | 0.005906 |
| 7 | 865 | 516 | 0.0005643 | 0.0006514 | 865 | 516 | 0.0126 | 0.01144 |
| 8 | 865 | 516 | 0.0006562 | 0.0006989 | 865 | 516 | 0.01198 | 0.00995 |
| 9 | 865 | 516 | 0.0008175 | 0.000714 | 865 | 516 | 0.01068 | 0.008186 |
| 10 | 865 | 516 | 0.001025 | 0.0007509 | 865 | 516 | 0.01827 | 0.009211 |
| 11 | 865 | 516 | 0.001481 | 0.0008629 | 865 | 516 | 0.0217 | 0.007522 |
| 12 | 865 | 516 | 0.00228 | 0.001146 | 865 | 516 | 0.03093 | 0.00834 |
| 13 | 865 | 516 | 0.00414 | 0.001749 | 865 | 516 | 0.04218 | 0.01478 |
| 14 | 865 | 516 | 0.006327 | 0.00247 | 865 | 516 | 0.02865 | 0.01152 |
| 15 | 865 | 516 | 0.008555 | 0.008797 | 865 | 516 | 0.08787 | 0.01226 |
| 16 | 865 | 516 | 0.0107 | 0.01345 | 865 | 516 | 0.1425 | 0.08469 |
| 17 | 865 | 516 | 0.02153 | 0.02699 | 865 | 516 | 0.139 | 0.09478 |
| 18 | 865 | 516 | 0.02631 | 0.03125 | 865 | 516 | 0.1033 | 0.06957 |
| 19 | 865 | 516 | 0.03002 | 0.03267 | 865 | 516 | 0.1948 | 0.07514 |
| 20 | 865 | 516 | 0.03368 | 0.03762 | 865 | 516 | 0.2667 | 0.06937 |
| 21 | 865 | 516 | 0.05098 | 0.04484 | 865 | 516 | 0.2757 | 0.1004 |
| 22 | 865 | 516 | 0.07108 | 0.07375 | 865 | 516 | 0.3073 | 0.09191 |
| 23 | 865 | 516 | 0.08214 | 0.09387 | 865 | 516 | 0.2539 | 0.1022 |
| 24 | 865 | 516 | 0.08698 | 0.1003 | 865 | 516 | 0.2647 | 0.0969 |
| 25 | 865 | 516 | 0.108 | 0.1198 | 865 | 516 | 0.3174 | 0.1001 |
| 26 | 865 | 516 | 0.1469 | 0.1628 | 865 | 516 | 0.2195 | 0.1328 |
| 27 | 865 | 516 | 0.1511 | 0.1667 | 865 | 516 | 0.3331 | 0.1262 |
| 28 | 865 | 516 | 0.1563 | 0.1697 | 865 | 516 | 0.2968 | 0.1364 |
| 29 | 865 | 516 | 0.1879 | 0.2147 | 865 | 516 | 0.2933 | 0.1659 |
| 30 | 865 | 516 | 0.1908 | 0.2227 | 865 | 516 | 0.2968 | 0.1552 |
| 31 | 865 | 516 | 0.1993 | 0.2378 | 865 | 516 | 0.2708 | 0.1262 |
| 32 | 865 | 516 | 0.2054 | 0.2435 | 865 | 516 | 0.2509 | 0.1427 |
| 33 | 865 | 516 | 0.2404 | 0.2888 | 865 | 516 | 0.2427 | 0.1144 |
| 34 | 865 | 516 | 0.2525 | 0.2946 | 865 | 516 | 0.3321 | 0.123 |
| 35 | 865 | 516 | 0.2624 | 0.3136 | 865 | 516 | 0.3126 | 0.1183 |
| 36 | 865 | 516 | 0.2893 | 0.4472 | 865 | 516 | 0.1772 | 0.1307 |
| 37 | 865 | 516 | 0.2996 | 0.4683 | 865 | 516 | 0.1502 | 0.1051 |
| 38 | 865 | 516 | 0.3136 | 0.4851 | 865 | 516 | 0.1535 | 0.1652 |

## Estimated expert sets

Ranking the 256 raw router logits gives different top-eight sets at **12,262 of 53,858** comparable layer and token pairs. The first layer with a different set is 1. These pairs come from one prompt and share context.

A tie means equal scores in eighth and ninth place. Excluded counts positions tied in either run, once per layer. Changed ignores expert order and excludes these positions. Last compares the final prompt position. The rankings are proxies for routing. The callback did not record dispatched expert IDs, and softmax rounding or tie handling could change the selected set.

| Layer | Stock ties | Extra ties | Excluded | Changed | First change | Last changed |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 0 | 0 | 0 | 0 | — | no |
| 1 | 0 | 0 | 0 | 15 | 873 | no |
| 2 | 0 | 1 | 1 | 39 | 871 | no |
| 3 | 0 | 0 | 0 | 46 | 888 | no |
| 4 | 0 | 0 | 0 | 50 | 868 | no |
| 5 | 0 | 0 | 0 | 67 | 882 | no |
| 6 | 0 | 0 | 0 | 90 | 874 | no |
| 7 | 0 | 0 | 0 | 132 | 867 | no |
| 8 | 0 | 0 | 0 | 113 | 867 | no |
| 9 | 0 | 0 | 0 | 131 | 875 | no |
| 10 | 0 | 0 | 0 | 155 | 868 | no |
| 11 | 0 | 0 | 0 | 182 | 868 | no |
| 12 | 0 | 0 | 0 | 212 | 867 | no |
| 13 | 0 | 0 | 0 | 255 | 868 | no |
| 14 | 0 | 0 | 0 | 199 | 868 | no |
| 15 | 0 | 0 | 0 | 310 | 868 | yes |
| 16 | 0 | 0 | 0 | 359 | 866 | yes |
| 17 | 0 | 0 | 0 | 357 | 867 | yes |
| 18 | 0 | 0 | 0 | 337 | 866 | no |
| 19 | 0 | 0 | 0 | 416 | 865 | no |
| 20 | 0 | 0 | 0 | 426 | 866 | yes |
| 21 | 0 | 0 | 0 | 440 | 866 | yes |
| 22 | 0 | 0 | 0 | 390 | 866 | no |
| 23 | 0 | 0 | 0 | 400 | 866 | yes |
| 24 | 0 | 0 | 0 | 445 | 866 | yes |
| 25 | 0 | 0 | 0 | 467 | 866 | no |
| 26 | 0 | 0 | 0 | 464 | 866 | yes |
| 27 | 0 | 0 | 0 | 482 | 866 | yes |
| 28 | 0 | 0 | 0 | 487 | 865 | yes |
| 29 | 0 | 0 | 0 | 479 | 866 | no |
| 30 | 0 | 0 | 0 | 478 | 865 | no |
| 31 | 0 | 0 | 0 | 488 | 866 | no |
| 32 | 0 | 0 | 0 | 496 | 865 | yes |
| 33 | 0 | 0 | 0 | 495 | 866 | yes |
| 34 | 0 | 0 | 0 | 460 | 865 | yes |
| 35 | 0 | 0 | 0 | 478 | 865 | yes |
| 36 | 0 | 0 | 0 | 479 | 866 | yes |
| 37 | 0 | 0 | 0 | 474 | 866 | yes |
| 38 | 0 | 0 | 0 | 469 | 865 | yes |

## Selected attention tensors

For recurrent layers, attn_output precedes gated normalization and the output projection. linear_attn_out follows that projection. On layers 3, 19 and 35, attn_output is the projected output of indexed attention.

| Tensor | Width | First | Changed | RMS | Last RMS |
|---|---:|---:|---:|---:|---:|
| `attn_output-0` | 4096 | 1313 | 68 | 8.4e-10 | 7.981e-10 |
| `linear_attn_out-0` | 2048 | 977 | 160 | 4.356e-06 | 0 |
| `attn_output-1` | 4096 | 865 | 516 | 2.978e-07 | 2.919e-07 |
| `linear_attn_out-1` | 2048 | 865 | 516 | 0.0002597 | 0.0004935 |
| `attn_output-2` | 4096 | 865 | 516 | 3.548e-06 | 2.72e-06 |
| `linear_attn_out-2` | 2048 | 865 | 516 | 0.001894 | 0.001738 |
| `attn_output-3` | 2048 | 865 | 516 | 0.001295 | 0.001838 |
| `attn_output-19` | 2048 | 865 | 516 | 0.0246 | 0.02043 |
| `attn_output-35` | 2048 | 865 | 516 | 0.05182 | 0.05581 |
| `linear_attn_out-38` | 2048 | 865 | 516 | 0.04896 | 0.07924 |

## Reproduction and limits

The extractor checks each logged tensor shape and byte count, reads only exact tensor names, ignores reshaped aliases and hashes the first 1,381 rows of each little-endian float32 dump. All later rows belong to generation and are excluded. Layer 39 is omitted because its output and router tensors are cropped to requested output positions and lack a complete prompt.

After collecting local dumps with `flip_capture.py`, regenerate the summary and report using NumPy (run version 2.5.5). The offline check uses the Python standard library to validate the archived summary, compare endpoints to the controls and rebuild the tables. Recomputing tensor statistics requires the local dumps.

```bash
python3 flip_layers.py --extract runs/capture --controls runs/controls --output runs/layers
python3 flip_layers.py --check
```
