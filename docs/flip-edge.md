# One float changes the first digit

On the selected stock prompt, changing only `linear_attn_out-0` at position 13, channel 7
(flat offset 26631, all indices zero-based) from 1.353247881 to
1.353248119 changed the greedy first digit from **5 to 1**.
These float32 values differ by two representable steps (2.384e-07).
This coordinate was selected by searching a projection difference. The intervention
shows sufficiency in this run. It cannot estimate prevalence or establish which
complete answer would be generated.

## Local sweep

Each row used a fresh process, the same 1,381 prompt tokens, zero cache reuse
and one generated token. The offset is in float32 steps from the original.
The first two runs captured all layers. The final two repeated those offsets
with selective capture and matched the recorded logits exactly.
Both immediate neighbors (−1 and +1) produced 1. The +1 and +2 runs matched
on both recorded logits. At +8 the digit returned to 5, so the response is
nonmonotonic. Only offsets 0 and +2 were replicated.

| Offset | Digit | Logit 1 minus logit 5 |
|---:|---:|---:|
| +0 | 5 | -1.597158 |
| +2 | 1 | +3.082254 |
| +1 | 1 | +3.082254 |
| -1 | 1 | +2.638678 |
| -2 | 5 | -0.859707 |
| +4 | 1 | +3.804684 |
| -4 | 5 | -0.308510 |
| +8 | 5 | -1.556583 |
| -8 | 5 | -1.123646 |
| +0 | 5 | -1.597158 |
| +2 | 1 | +3.082254 |

## How the difference spreads

Layer 0 ends with 1 changed float at position 13
(absolute difference 1.49e-08). The first inferred top-eight set changes
occur at layer 2 on 20 positions. At the earliest
one, position 212, the set loses [159] and gains [75].
A targeted follow-up could swap those two router scores on the +2 run at that
position, preserving the score distribution while exchanging expert identities.

Rows count prompt positions with any unequal float. RMS values use all 8,192
`l_last` elements per position, aggregated across the prompt or restricted to
its last position. Router rows compare 256 `ffn_moe_logits` scores per position.
Sets ignore order and exclude exact eighth/ninth ties on either side. These
are inferences from raw scores. Actual dispatch, routing weights and a causal
role for any particular expert remain unverified. Only exact tensor names
are compared. Layer 39 is omitted because its output is cropped.

| Layer | Output rows | Output RMS | Last RMS | Router rows | Changed sets | First set change | Excluded ties |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 4.43e-12 | 0 | 0 | 0 | — | 0 |
| 1 | 1344 | 1.49e-06 | 0 | 778 | 0 | — | 0 |
| 2 | 1365 | 0.000113 | 8.82e-05 | 1360 | 20 | 212 | 0 |
| 3 | 1365 | 0.000243 | 0.000217 | 1364 | 69 | 44 | 0 |
| 4 | 1368 | 0.000374 | 0.000234 | 1368 | 96 | 21 | 1 |
| 5 | 1368 | 0.000602 | 0.000312 | 1368 | 169 | 29 | 0 |
| 6 | 1368 | 0.000743 | 0.00049 | 1368 | 230 | 23 | 0 |
| 7 | 1368 | 0.00089 | 0.000684 | 1368 | 368 | 26 | 0 |
| 8 | 1368 | 0.00106 | 0.000721 | 1368 | 309 | 23 | 0 |
| 9 | 1368 | 0.00134 | 0.000733 | 1368 | 334 | 23 | 0 |
| 10 | 1368 | 0.00175 | 0.000772 | 1368 | 418 | 26 | 0 |
| 11 | 1368 | 0.00264 | 0.000884 | 1368 | 531 | 26 | 0 |
| 12 | 1368 | 0.004 | 0.00125 | 1368 | 583 | 18 | 0 |
| 13 | 1368 | 0.00686 | 0.00193 | 1368 | 726 | 21 | 0 |
| 14 | 1368 | 0.0104 | 0.00279 | 1368 | 526 | 50 | 0 |
| 15 | 1368 | 0.0139 | 0.0036 | 1368 | 879 | 28 | 0 |
| 16 | 1368 | 0.0184 | 0.00505 | 1368 | 1012 | 20 | 0 |
| 17 | 1368 | 0.0349 | 0.0089 | 1368 | 976 | 19 | 0 |
| 18 | 1368 | 0.0438 | 0.0113 | 1368 | 954 | 22 | 0 |
| 19 | 1368 | 0.0496 | 0.0119 | 1368 | 1161 | 14 | 0 |
| 20 | 1368 | 0.0559 | 0.013 | 1368 | 1186 | 16 | 0 |
| 21 | 1368 | 0.0823 | 0.0164 | 1368 | 1183 | 17 | 0 |
| 22 | 1368 | 0.12 | 0.029 | 1368 | 1089 | 16 | 0 |
| 23 | 1368 | 0.146 | 0.054 | 1368 | 1134 | 14 | 0 |
| 24 | 1368 | 0.157 | 0.0601 | 1368 | 1229 | 16 | 0 |
| 25 | 1368 | 0.2 | 0.0715 | 1368 | 1284 | 18 | 0 |
| 26 | 1368 | 0.286 | 0.108 | 1368 | 1228 | 16 | 0 |
| 27 | 1368 | 0.295 | 0.112 | 1368 | 1306 | 15 | 0 |
| 28 | 1368 | 0.304 | 0.114 | 1368 | 1297 | 13 | 0 |
| 29 | 1368 | 0.368 | 0.145 | 1368 | 1293 | 14 | 0 |
| 30 | 1368 | 0.373 | 0.15 | 1368 | 1300 | 14 | 0 |
| 31 | 1368 | 0.39 | 0.164 | 1368 | 1306 | 16 | 0 |
| 32 | 1368 | 0.401 | 0.174 | 1368 | 1307 | 15 | 0 |
| 33 | 1368 | 0.453 | 0.215 | 1368 | 1317 | 13 | 0 |
| 34 | 1368 | 0.47 | 0.227 | 1368 | 1273 | 16 | 0 |
| 35 | 1368 | 0.487 | 0.246 | 1368 | 1285 | 16 | 0 |
| 36 | 1368 | 0.554 | 0.351 | 1368 | 1299 | 18 | 0 |
| 37 | 1368 | 0.571 | 0.379 | 1368 | 1263 | 14 | 0 |
| 38 | 1368 | 0.597 | 0.398 | 1368 | 1247 | 14 | 0 |

## Reproduction

With NumPy and local captures, run
`python3 flip_edge_report.py --extract runs/edge --output runs/edge-summary`.
Use a fresh directory for `summary.json` and `report.md`. Extraction checks every
preimage, replacement and aligned tensor layout.
`python3 flip_edge_report.py --check` uses the [saved summary](../results/flip/edge/summary.json)
and standard library to validate the sweep and regenerate the text in memory.
Recomputing tensor differences requires the original dumps.
