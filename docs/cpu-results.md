# Seven requests on the CPU

Intel(R) Core(TM) Ultra 9 285K, CPU only. 18 independently generated files per size, 432 sessions and 3,024 timed requests. Each file appears in both usage patterns and both policy orders. [Design](cpu-protocol.md) · [Configuration](../results/cpu/config.json) · [Sessions](../results/cpu/sessions.jsonl)

## Total time saved over seven requests

For each file, subtract extra-512 time from stock-512 time in each order, then average the two differences. Positive values favor extra-512. The range shows individual file estimates. The last columns show medians before averaging orders.

| Functions | Pattern | Median saved (s) | Range (s) | Extra faster | Stock first (s) | Extra first (s) |
|---:|---|---:|---:|---:|---:|---:|
| 32 | lookup | +24.60 | +23.31 to +25.28 | 18/18 | +24.60 | +24.32 |
| 32 | mixed | +19.93 | +19.18 to +21.12 | 18/18 | +20.03 | +19.82 |
| 48 | lookup | +27.62 | +26.78 to +28.20 | 18/18 | +27.64 | +27.53 |
| 48 | mixed | +22.30 | +21.40 to +23.38 | 18/18 | +22.26 | +22.29 |
| 96 | lookup | +28.59 | +27.82 to +30.03 | 18/18 | +28.84 | +28.40 |
| 96 | mixed | +23.49 | +22.97 to +24.98 | 18/18 | +23.50 | +23.47 |

## When did the extra checkpoint stay ahead?

Median cumulative seconds saved through each request. Request 1 includes the uncached prompt. The last column lists the first sustained lead by request number, with file counts in parentheses. A lead must persist through request 7.

| Functions | Pattern | 1 | 2 | 3 | 4 | 5 | 6 | 7 | Sustained lead |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 32 | lookup | -0.42 | +3.64 | +7.79 | +11.98 | +16.14 | +20.38 | +24.60 | 2 (18) |
| 32 | mixed | -0.31 | +3.80 | +7.92 | +7.43 | +11.60 | +15.77 | +19.93 | 2 (18) |
| 48 | lookup | -0.28 | +4.35 | +8.96 | +13.59 | +18.29 | +22.92 | +27.62 | 2 (18) |
| 48 | mixed | -0.32 | +4.30 | +8.94 | +8.57 | +13.05 | +17.57 | +22.30 | 2 (18) |
| 96 | lookup | -0.40 | +4.32 | +9.14 | +14.07 | +18.85 | +23.70 | +28.59 | 1 (5), 2 (13) |
| 96 | mixed | -0.40 | +4.42 | +9.34 | +8.99 | +13.81 | +18.67 | +23.49 | 2 (18) |

## Which edits benefited?

Exploratory analysis added during collection. Each row isolates the edited request within mixed sessions. We compute each file’s paired saving for that request before taking the median. Edit position and turn order vary together.

| Functions | Edited function | Median saved (s) | Extra faster |
|---:|---|---:|---:|
| 32 | Middle | -0.40 | 0/18 |
| 32 | Penultimate | +4.19 | 18/18 |
| 48 | Middle | -0.45 | 0/18 |
| 48 | Penultimate | +4.59 | 18/18 |
| 96 | Middle | -0.22 | 0/18 |
| 96 | Penultimate | +4.88 | 18/18 |

## Processed input and answer checks

Median processed tokens at three requests. In mixed sessions request 4 changes a middle function and request 6 changes the penultimate one. Exact counts include all requests in both orders. Old answers count edited requests returning the previous target value. Repeats share labels and do not provide independent accuracy samples.

| Functions | Pattern | Policy | Request 2 | Request 4 | Request 6 | Exact | Old answers |
|---:|---|---|---:|---:|---:|---:|---:|
| 32 | lookup | stock-512 | 472 | 472 | 472 | 252/252 | — |
| 32 | lookup | extra-512 | 68 | 68 | 68 | 252/252 | — |
| 32 | mixed | stock-512 | 472 | 472 | 472 | 252/252 | 0/72 |
| 32 | mixed | extra-512 | 68 | 472 | 68 | 252/252 | 0/72 |
| 48 | lookup | stock-512 | 516 | 516 | 516 | 252/252 | — |
| 48 | lookup | extra-512 | 68 | 68 | 68 | 252/252 | — |
| 48 | mixed | stock-512 | 516 | 516 | 516 | 252/252 | 0/72 |
| 48 | mixed | extra-512 | 68 | 516 | 68 | 252/252 | 0/72 |
| 96 | lookup | stock-512 | 516 | 516 | 516 | 252/252 | — |
| 96 | lookup | extra-512 | 68 | 68 | 68 | 252/252 | — |
| 96 | mixed | stock-512 | 516 | 1368 | 516 | 252/252 | 0/72 |
| 96 | mixed | extra-512 | 68 | 1368 | 68 | 252/252 | 0/72 |

## What if the late edit comes first?

A separate post hoc check swapped the two target positions on one fresh 48-function file. This puts the penultimate edit on request 4 and the middle edit on request 6. Each cell reports stock time minus extra time in seconds for that request. Two orders on one file are a limited check on turn order. [Reversal traces](../results/cpu/reverse.jsonl)

| Request | Edited function | Stock first (s) | Extra first (s) |
|---:|---|---:|---:|
| 4 | Penultimate | +4.57 | +4.77 |
| 6 | Middle | -0.16 | -1.29 |

Exact answers across both policies and orders were 28/28. These requests are excluded from the main tables.
