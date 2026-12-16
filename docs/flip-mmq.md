# Where do the layer 0 projection outputs first differ?

This probe replays one prompt asking for `item_59()`. Its correct answer is 100. Stock and extra process the same 1,381 tokens with checkpoint writes and reuse disabled. Stock processes 512 tokens starting at zero-based position 865. Extra processes 448, then 64. The common interval ends just before token 1,313.

## Baseline alignment

The measured column tile widths J were 128 for stock and 112 for extra. Within [865, 1313), different tile indices occur at [977, 993), [1089, 1121), [1201, 1249). These intervals match the observed projection output windows (96 token rows, 159,688 differing float32 words). 0 input rows differed in that interval.

The tile index is the local token offset divided by J, rounded down. This alignment check describes where a change could occur. It cannot by itself determine which operation changed the model’s answer.

## Launch geometry and answer checks

Each row covers two separate requests, first with activation capture off and then with capture on. Their traced launch shapes must agree. The table shows the launch starting at token 865 for `blk.0.ssm_out.weight` (4,096 inputs, 2,048 outputs). I counts output rows per tile and J counts token columns. The grid column gives default → actual CUDA blocks. Gap is the pre-sampling logit for digit 1 minus that for digit 5.

| Policy | Probe | Columns | I × J | Tiles | Grid | Answer off / on | Gap off / on |
|---|---|---:|---:|---:|---:|---|---|
| stock | baseline | 512 | 128 × 128 | 64 | 84 → 84 | 59 / 59 | -1.597 / -1.597 |
| stock | width112 | 512 | 128 × 112 | 80 | 80 → 80 | 100 / 100 | +2.705 / +2.705 |
| stock | width128 | 512 | 128 × 128 | 64 | 84 → 84 | 59 / 59 | -1.597 / -1.597 |
| stock | one-tile | 512 | 128 × 128 | 64 | 84 → 64 | 100 / 100 | +2.705 / +2.705 |
| stock | one-tile112 | 512 | 128 × 112 | 80 | 80 → 80 | 100 / 100 | +2.705 / +2.705 |
| stock | one-tile128 | 512 | 128 × 128 | 64 | 84 → 64 | 100 / 100 | +2.705 / +2.705 |
| stock | dense | 512 | 128 × 128 | 64 | 84 → 64 | 100 / 100 | +0.874 / +0.874 |
| stock | all | 512 | 128 × 128 | 64 | 84 → 64 | 100 / 100 | +0.874 / +0.874 |
| extra | baseline | 448 | 128 × 112 | 64 | 84 → 84 | 100 / 100 | +2.449 / +2.449 |
| extra | width112 | 448 | 128 × 112 | 64 | 84 → 84 | 100 / 100 | +2.449 / +2.449 |
| extra | width128 | 448 | 128 × 128 | 64 | 84 → 84 | 100 / 100 | +1.927 / +1.927 |
| extra | one-tile | 448 | 128 × 112 | 64 | 84 → 64 | 100 / 100 | +1.237 / +1.237 |
| extra | one-tile112 | 448 | 128 × 112 | 64 | 84 → 64 | 100 / 100 | +1.237 / +1.237 |
| extra | one-tile128 | 448 | 128 × 128 | 64 | 84 → 64 | 100 / 100 | +1.237 / +1.237 |
| extra | dense | 448 | 128 × 112 | 64 | 84 → 64 | 100 / 100 | +3.271 / +3.271 |
| extra | all | 448 | 128 × 112 | 64 | 84 → 64 | 100 / 100 | +3.271 / +3.271 |

Capture off and on agreed on 16/16 answers and on both recorded logits in 16/16 pairs. A callback can change execution. Matching endpoints cannot validate unobserved intermediate values.

Width probes request J = 112 or 128. One-tile probes assign one CUDA block per output tile, avoiding a split of the reduction across blocks. The combined probes do both. Width changes can also change the number of tiles and the default grid. Dense and all override the grid more broadly, for dense or all eligible quantized matrix multiplies respectively.

## Stock versus extra with the same intervention

Input is `final_output-0` after gated normalization. Output is `linear_attn_out-0` after projection. Each count is the number of token rows with any difference in the float32 bit patterns. Ranges include their start and exclude their end. A dash means no differing rows. An unavailable dump is marked n/a.

| Probe | Input [0, 865) | Output [0, 865) | Input [865, 1313) | Output [865, 1313) | Output windows in [865, 1313) |
|---|---:|---:|---:|---:|---|
| baseline | 0 | 0 | 0 | 96 | [977, 993), [1089, 1121), [1201, 1249) |
| width112 | 0 | 512 | 0 | 448 | [865, 1313) |
| width128 | 0 | 0 | 0 | 0 | — |
| one-tile | 0 | 512 | 0 | 0 | — |
| one-tile112 | 0 | 512 | 0 | 0 | — |
| one-tile128 | 0 | 512 | 0 | 0 | — |
| dense | 0 | 0 | 0 | 0 | — |
| all | 0 | 0 | 0 | 0 | — |

## Each intervention versus its own baseline

The server’s 852-token batch splits into 512 and 340. A stock intervention filtered to 512 columns also reaches the earlier launch at [13, 525). The corresponding extra filter targets only the 448-column launch. The pre-865 columns check for changes before the main comparison.

| Policy and probe | Input [0, 865) | Output [0, 865) | Input [865, 1313) | Output [865, 1313) | Output windows in [865, 1313) |
|---|---:|---:|---:|---:|---|
| stock width112 | 0 | 512 | 0 | 448 | [865, 1313) |
| stock width128 | 0 | 0 | 0 | 0 | — |
| stock one-tile | 0 | 512 | 0 | 448 | [865, 1313) |
| stock one-tile112 | 0 | 512 | 0 | 448 | [865, 1313) |
| stock one-tile128 | 0 | 512 | 0 | 448 | [865, 1313) |
| stock dense | 852 | 852 | 448 | 448 | [865, 1313) |
| stock all | 852 | 852 | 448 | 448 | [865, 1313) |
| extra width112 | 0 | 0 | 0 | 0 | — |
| extra width128 | 0 | 0 | 0 | 96 | [977, 993), [1089, 1121), [1201, 1249) |
| extra one-tile | 0 | 0 | 0 | 448 | [865, 1313) |
| extra one-tile112 | 0 | 0 | 0 | 448 | [865, 1313) |
| extra one-tile128 | 0 | 0 | 0 | 448 | [865, 1313) |
| extra dense | 852 | 852 | 448 | 448 | [865, 1313) |
| extra all | 852 | 852 | 448 | 448 | [865, 1313) |

## Evidence boundary

This is a diagnostic on a selected prompt and one CUDA build. If inputs differ, an output difference can originate upstream. Even equal projection inputs and a changed output cannot establish that this layer caused a later answer change. The broad interventions can affect many other layers.

The [summary](../results/flip/mmq/summary.json) preserves request records, SHA-256 digests, counts and all difference windows, including [1313, 1381). Generated tokens are excluded. Offline verification checks the schedule, launch geometry and consistency of the saved statistics. Recomputing the differences requires the local activation dumps.

[Collector](../flip_mmq.py) · [Probe patch](../patches/mmq-probe.patch) · [Extractor](../flip_mmq_report.py)
