# How often does one extra prefill cut change the full answer?

Four selected prompts each have the answer 100. The original asks for item_59. Rename changes its name to item_41. The other two files were selected for errors in the earlier precision test. These 720 requests cover four prompts, four policies and 45 schedules. They are repeated measurements on selected inputs.

All requests are greedy, with checkpoint writes, reuse and API score logging disabled. The reference schedule processes 13 + 852 + 512 + 4 tokens. Each of 44 alternatives splits only the 512-token batch. Offsets count tokens remaining after the added cut. Offset 68 makes the split 448 + 64.

Stock uses Q8_0 keys and values. Whole requests one CUDA block per output tile on eligible quantized matrix multiplies. V16 uses F16 values. Both combines the two changes. The diagnostic build differs from the standalone flag build.

## Full responses

Changed compares each added cut with the same policy and prompt without an added cut. Exact counts stripped full answers equal to 100 across all 45 schedules. Gains and losses compare against stock on the same schedule and prompt. A gain means only the variant was correct. A loss means only stock was correct.

| Prompt | Policy | Changed | Exact | Gains | Losses | Wrong answers (count) |
|---|---|---:|---:|---:|---:|---|
| All | stock | 47/176 | 164/180 | — | — | 37 (8), 59 (7), 934 (1) |
| All | whole | 7/176 | 173/180 | 15 | 6 | 59 (7) |
| All | v16 | 5/176 | 175/180 | 14 | 3 | 37 (3), 59 (2) |
| All | both | 1/176 | 179/180 | 16 | 1 | 59 (1) |
| original | stock | 38/44 | 38/45 | — | — | 59 (7) |
| original | whole | 7/44 | 38/45 | 6 | 6 | 59 (7) |
| original | v16 | 2/44 | 43/45 | 6 | 1 | 59 (2) |
| original | both | 1/44 | 44/45 | 7 | 1 | 59 (1) |
| heldout-011 | stock | 8/44 | 37/45 | — | — | 37 (8) |
| heldout-011 | whole | 0/44 | 45/45 | 8 | 0 | — |
| heldout-011 | v16 | 3/44 | 42/45 | 7 | 2 | 37 (3) |
| heldout-011 | both | 0/44 | 45/45 | 8 | 0 | — |
| heldout-212 | stock | 1/44 | 44/45 | — | — | 934 (1) |
| heldout-212 | whole | 0/44 | 45/45 | 1 | 0 | — |
| heldout-212 | v16 | 0/44 | 45/45 | 1 | 0 | — |
| heldout-212 | both | 0/44 | 45/45 | 1 | 0 | — |
| rename | stock | 0/44 | 45/45 | — | — | — |
| rename | whole | 0/44 | 45/45 | 0 | 0 | — |
| rename | v16 | 0/44 | 45/45 | 0 | 0 | — |
| rename | both | 0/44 | 45/45 | 0 | 0 | — |

## Original prompt

Gap is the first-step raw logit for 1 minus the logit for 5. The minimum favors 1 least relative to 5. Other digits can compete and later tokens can change. The full answer is graded independently.

| Policy | Minimum gap | Offsets at minimum | Maximum gap |
|---|---:|---|---:|
| stock | -3.49911 | 6 | +6.31061 |
| whole | -3.13977 | 508 | +5.93858 |
| v16 | -1.56845 | 12 | +5.46527 |
| both | -3.05231 | 40 | +6.09570 |

Each cell gives the full answer followed by the digit gap.

| Offset | Stock | Whole | V16 | Both |
|---:|---:|---:|---:|---:|
| None | 59 (-1.597) | 100 (+0.874) | 100 (+4.853) | 100 (+3.480) |
| 5 | 100 (+1.995) | 100 (+2.189) | 100 (+1.572) | 100 (+1.693) |
| 6 | 59 (-3.499) | 100 (+0.567) | 100 (+3.003) | 100 (+4.293) |
| 7 | 59 (-2.632) | 100 (+3.422) | 100 (+1.955) | 100 (+3.028) |
| 8 | 100 (+1.755) | 100 (+2.526) | 100 (+0.418) | 100 (+4.796) |
| 12 | 59 (-0.794) | 100 (+0.670) | 59 (-1.568) | 100 (+1.465) |
| 16 | 100 (+0.598) | 100 (+2.496) | 100 (+1.490) | 100 (+2.039) |
| 20 | 100 (+0.286) | 100 (+4.784) | 100 (+1.343) | 100 (+0.991) |
| 24 | 100 (+2.727) | 100 (+1.885) | 100 (+1.131) | 100 (+1.853) |
| 28 | 100 (+4.364) | 100 (+3.463) | 100 (+3.345) | 100 (+0.468) |
| 32 | 100 (+4.291) | 100 (+3.172) | 100 (+4.485) | 100 (+2.603) |
| 36 | 100 (+0.985) | 100 (+1.456) | 100 (+3.734) | 100 (+4.711) |
| 40 | 100 (+6.311) | 100 (+3.588) | 100 (+0.327) | 59 (-3.052) |
| 48 | 100 (+2.032) | 100 (+3.719) | 100 (+2.819) | 100 (+3.377) |
| 56 | 100 (+3.121) | 100 (+1.803) | 100 (+4.044) | 100 (+2.038) |
| 60 | 100 (+2.506) | 100 (+2.039) | 100 (+2.412) | 100 (+0.839) |
| 63 | 100 (+0.662) | 100 (+0.040) | 100 (+2.921) | 100 (+3.372) |
| 64 | 59 (-1.359) | 100 (+3.069) | 100 (+1.558) | 100 (+4.858) |
| 65 | 100 (+1.341) | 59 (-0.941) | 100 (+5.457) | 100 (+3.467) |
| 66 | 100 (+3.100) | 100 (+0.186) | 100 (+3.922) | 100 (+2.816) |
| 67 | 100 (+0.706) | 100 (+2.009) | 100 (+4.029) | 100 (+3.608) |
| 68 | 100 (+2.449) | 100 (+3.271) | 100 (+2.254) | 100 (+3.467) |
| 69 | 100 (+1.011) | 100 (+4.143) | 100 (+4.789) | 100 (+1.638) |
| 70 | 100 (+1.857) | 59 (-0.501) | 100 (+1.052) | 100 (+1.573) |
| 71 | 100 (+1.342) | 100 (+0.664) | 100 (+4.963) | 100 (+3.551) |
| 72 | 100 (+2.537) | 100 (+1.804) | 100 (+1.291) | 100 (+3.505) |
| 76 | 100 (+2.515) | 100 (+0.380) | 100 (+1.594) | 100 (+6.096) |
| 80 | 100 (+0.608) | 100 (+5.939) | 100 (+1.955) | 100 (+3.583) |
| 96 | 59 (-0.230) | 100 (+0.408) | 100 (+2.760) | 100 (+1.859) |
| 112 | 59 (-1.095) | 59 (-0.785) | 100 (+3.526) | 100 (+4.324) |
| 128 | 100 (+2.116) | 100 (+0.969) | 100 (+5.465) | 100 (+2.407) |
| 132 | 100 (+2.738) | 100 (+0.875) | 100 (+3.684) | 100 (+1.609) |
| 160 | 100 (+2.288) | 59 (-1.485) | 59 (-0.267) | 100 (+3.392) |
| 192 | 100 (+3.098) | 100 (+0.786) | 100 (+3.719) | 100 (+1.162) |
| 224 | 100 (+1.057) | 100 (+1.882) | 100 (+2.172) | 100 (+0.387) |
| 256 | 100 (+2.036) | 59 (-0.059) | 100 (+2.256) | 100 (+5.615) |
| 260 | 100 (+0.151) | 100 (+5.015) | 100 (+1.295) | 100 (+1.904) |
| 320 | 100 (+1.046) | 100 (+0.391) | 100 (+1.529) | 100 (+0.530) |
| 384 | 100 (+2.724) | 100 (+2.617) | 100 (+2.856) | 100 (+3.773) |
| 448 | 100 (+3.971) | 100 (+3.360) | 100 (+2.737) | 100 (+3.321) |
| 480 | 100 (+2.959) | 100 (+3.129) | 100 (+3.553) | 100 (+1.575) |
| 496 | 100 (+2.384) | 100 (+1.892) | 100 (+0.828) | 100 (+1.724) |
| 508 | 100 (+3.044) | 59 (-3.140) | 100 (+2.513) | 100 (+3.844) |
| 512 | 100 (+1.576) | 59 (-0.913) | 100 (+2.569) | 100 (+1.717) |
| 515 | 100 (+2.616) | 100 (+0.926) | 100 (+2.821) | 100 (+3.362) |

## Earlier controls

On the original prompt, stock matched 45/45 full answers and 45/45 recorded digit gaps from the earlier plain no-write sweep. Gaps are compared before display rounding. The controls came from a separate build.

For the original at offsets None and 68, stock and whole also have matching schedules in the earlier MMQ probe with capture off (baseline and all). Full answers matched in 4/4 pairs and both recorded logits in 4/4.

The earlier precision test used checkpoint writes. Its extra policy has the same prefill cuts as stock with offset 68 here. This table compares full answers on the two selected files. The earlier kv16 failure has no matching precision setting here.

| File | Earlier policy | Current policy | Offset | Earlier | Current |
|---|---|---|---:|---:|---:|
| heldout-011 | stock | stock | None | 100 | 100 |
| heldout-011 | extra | stock | 68 | 37 | 37 |
| heldout-011 | v16 | v16 | None | 100 | 100 |
| heldout-212 | stock | stock | None | 100 | 100 |
| heldout-212 | extra | stock | 68 | 100 | 100 |
| heldout-212 | v16 | v16 | None | 100 | 100 |

## Limits

These cuts were chosen for diagnosis. Their frequencies do not represent a traffic distribution. A stable answer across this grid cannot establish invariance to other batch shapes, prompts or devices. The sweep does not measure serving speed.

[Collector](../flip_stress.py) · [Raw rows](../results/flip/stress/rows.jsonl) · [Earlier controls](flip-controls.md) · [Precision test](flip-validation.md)
