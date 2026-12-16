# Which activation swaps change the first token?

Every request asks for the value of `item_59()` on the same selected file. The correct integer is `100`. Generation stops after one token. A leading `1` alone cannot establish that the full answer would be correct. The gap is the raw logit for `1` minus the logit for `5`. Positive gaps favor `1` over `5`.

## Does writing back the same activation change the decision?

Base runs with the callback but no replacements. Self writes back the recipient’s own captured layer 35 residual across the full prompt. Both request API scores. This control covers one layer only. No request wrote or restored a prompt checkpoint.

| Recipient | Prompt batches | Base token | Base gap | Self token | Self gap | Same raw pair |
|---|---|---:|---:|---:|---:|---|
| stock | 13 + 852 + 512 + 4 | 5 | -1.5972 | 5 | -1.5972 | yes |
| extra | 13 + 852 + 448 + 64 + 4 | 1 | +2.4492 | 1 | +2.4492 | yes |

## Single-layer residual swaps

Stock receives extra’s saved values and extra receives stock’s. For each region we replaced `l_last` at one layer per request. Layer indices and prompt positions are zero-based and inclusive. The last column groups changed layers by their new first token. Each change is relative to the recipient’s base.

**Partial swaps overwrite the whole tensor.** Positions outside the named region receive the recipient’s previously captured baseline values. The regions overlap. These comparisons cannot isolate an individual token’s natural contribution.

| Recipient | Region (positions) | Changed | Gap range | New token and layers |
|---|---|---:|---:|---|
| stock | all (0–1380) | 36/39 | -2.821 to +4.320 | `1` at 0, 2–9, 12–38 |
| stock | question (1369–1380) | 37/39 | -2.661 to +3.942 | `1` at 0–9, 11, 13–38 |
| stock | last (1380) | 37/39 | -1.878 to +2.994 | `1` at 1–7, 9–38 |
| stock | late (1313–1376) | 13/39 | -1.721 to +4.512 | `1` at 0, 2–10, 13, 16–17 |
| stock | early (865–1312) | 14/39 | -2.185 to +3.001 | `1` at 1–4, 6–8, 10–13, 16, 18–19 |
| stock | last4 (1377–1380) | 34/39 | -3.685 to +3.189 | `1` at 3–5, 7–11, 13–38 |
| stock | source (865–1368) | 16/39 | -1.677 to +5.925 | `1` at 1–11, 16–20 |
| stock | body (865–1376) | 19/39 | -1.748 to +4.591 | `1` at 0–10, 12–19 |
| extra | all (0–1380) | 31/39 | -2.206 to +3.322 | `5` at 0, 4, 7, 9–14, 16, 18–38 |
| extra | question (1369–1380) | 24/39 | -1.835 to +3.049 | `5` at 0, 8, 12–14, 20–38 |
| extra | last (1380) | 19/39 | -1.693 to +3.358 | `5` at 20–38 |
| extra | late (1313–1376) | 3/39 | -0.739 to +3.240 | `5` at 4–6 |
| extra | early (865–1312) | 2/39 | -2.571 to +5.248 | `5` at 10, 12 |
| extra | last4 (1377–1380) | 23/39 | -1.991 to +3.593 | `5` at 1, 8, 13, 15, 20–38 |
| extra | source (865–1368) | 4/39 | -1.506 to +4.912 | `5` at 0–1, 4, 10 |
| extra | body (865–1376) | 4/39 | -2.906 to +4.324 | `5` at 0, 2, 10, 12 |

## Router scores fixed across multiple layers

Each cell gives the first token and gap for a layer range. Bold marks a token change from base. Each request clamps all 256 `ffn_moe_logits` scores at every listed layer, using the same donor and baseline rule as above. Later gates in that range cannot respond freely to earlier swaps. A group effect does not identify a single decisive layer or expert.

| Recipient | Region (positions) | 0–38 | 0–9 | 10–19 | 20–29 | 30–38 |
|---|---|---:|---:|---:|---:|---:|
| stock | all (0–1380) | **1** (+2.984) | **1** (+1.388) | **1** (+0.891) | **1** (+1.952) | 5 (-1.272) |
| stock | last (1380) | **1** (+2.113) | **1** (+1.568) | **1** (+1.666) | **1** (+0.741) | 5 (-1.303) |
| stock | question (1369–1380) | **1** (+2.852) | 5 (-0.675) | **1** (+1.996) | **1** (+3.224) | 5 (-1.371) |
| stock | source (865–1368) | 5 (-0.989) | **1** (+2.664) | **1** (+0.678) | 5 (-1.401) | 5 (-1.364) |
| stock | body (865–1376) | 5 (-1.447) | **1** (+1.142) | **1** (+1.327) | 5 (-1.729) | 5 (-1.350) |
| stock | last4 (1377–1380) | **1** (+2.661) | 5 (-2.723) | **1** (+1.909) | **1** (+1.943) | 5 (-1.314) |
| extra | all (0–1380) | **5** (-1.324) | 1 (+2.273) | 1 (+0.626) | 1 (+0.599) | 1 (+2.107) |
| extra | last (1380) | **5** (-2.084) | 1 (+1.275) | **5** (-2.022) | 1 (+1.159) | 1 (+1.431) |
| extra | question (1369–1380) | **5** (-1.608) | **5** (-3.172) | 1 (+1.733) | 1 (+0.367) | 1 (+1.952) |
| extra | source (865–1368) | 1 (+2.867) | **5** (-2.470) | 1 (+2.834) | 1 (+2.823) | 1 (+2.746) |
| extra | body (865–1376) | 1 (+3.205) | 1 (+0.313) | **5** (-0.628) | 1 (+3.240) | 1 (+2.909) |
| extra | last4 (1377–1380) | **5** (-1.939) | 1 (+0.988) | 1 (+1.243) | 1 (+0.477) | 1 (+1.860) |

All interventions reuse one prompt and two captured runs. The archive records the requested replacements, decisions and scores. The activation buffers stay local, so offline checks cannot verify their contents or reproduce the forward passes.
