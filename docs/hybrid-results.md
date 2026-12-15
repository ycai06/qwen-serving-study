# The same 54 files with GPU offload

GPU, driver and memory reported by nvidia-smi were NVIDIA GeForce RTX 5080, 595.112.07, 16303 MiB. The host used an Intel(R) Core(TM) Ultra 9 285K. This replay matches all 3,024 prompt hashes to the CPU run and checks the server executable and weight hashes. Separate runs cannot isolate hardware effects from changes in background load.

The archived runs took place on different days. [CPU study](cpu-results.md) · [Protocol](placement-protocol.md) · [Configuration](../results/hybrid/config.json) · [Raw sessions](../results/hybrid/sessions.jsonl)

## Seven-request savings from adding the checkpoint

Subtract extra time from stock time within a file and order, average the two orders, then take the median across files. Positive seconds favor extra. The last two columns refer to the hybrid setup. A sustained lead starts on the first request where the cumulative saving stays positive through request 7. Parentheses give file counts.

| Functions | Pattern | CPU (s) | Hybrid (s) | Hybrid wins | First sustained lead |
|---:|---|---:|---:|---:|---|
| 32 | lookup | +24.60 | +1.98 | 18/18 | 2 (3), 3 (14), 4 (1) |
| 32 | mixed | +19.93 | +0.81 | 18/18 | 5 (6), 6 (10), 7 (2) |
| 48 | lookup | +27.62 | +1.06 | 17/18 | 2 (2), 3 (3), 4 (6), 5 (5), 6 (1), none (1) |
| 48 | mixed | +22.30 | +0.41 | 16/18 | 5 (2), 6 (9), 7 (5), none (2) |
| 96 | lookup | +28.59 | +1.23 | 17/18 | 2 (3), 3 (3), 4 (8), 5 (3), none (1) |
| 96 | mixed | +23.49 | +0.09 | 11/18 | 5 (1), 6 (5), 7 (5), none (7) |

## Did the winner change when the order reversed?

The first two numeric columns show median hybrid savings over seven requests in each policy order. A flip means each policy won once on the same file. Ties do not count. A flip can reflect ordinary timing variation as well as execution order because the stock-first run always came first.

| Functions | Pattern | Stock first (s) | Extra first (s) | Hybrid flips | CPU flips |
|---:|---|---:|---:|---:|---:|
| 32 | lookup | +1.96 | +1.92 | 0/18 | 0/18 |
| 32 | mixed | +0.83 | +0.81 | 2/18 | 0/18 |
| 48 | lookup | +1.18 | +1.04 | 3/18 | 0/18 |
| 48 | mixed | +0.45 | +0.43 | 6/18 | 0/18 |
| 96 | lookup | +1.14 | +1.31 | 1/18 | 0/18 |
| 96 | mixed | -0.05 | +0.25 | 11/18 | 0/18 |

## Hybrid cumulative savings by request (seconds)

Request 1 is uncached. Mixed sessions edit a middle function on request 4 and the penultimate function on request 6. Other follow-ups change only the question.

| Functions | Pattern | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | lookup | -0.72 | -0.26 | +0.15 | +0.59 | +1.05 | +1.54 | +1.98 |
| 32 | mixed | -0.72 | -0.26 | +0.17 | -0.56 | -0.13 | +0.32 | +0.81 |
| 48 | lookup | -0.72 | -0.42 | -0.15 | +0.15 | +0.47 | +0.81 | +1.06 |
| 48 | mixed | -0.63 | -0.24 | +0.07 | -0.64 | -0.27 | +0.10 | +0.41 |
| 96 | lookup | -0.68 | -0.44 | -0.17 | +0.18 | +0.58 | +0.92 | +1.23 |
| 96 | mixed | -0.66 | -0.35 | -0.08 | -0.91 | -0.56 | -0.23 | +0.09 |

## Hybrid answer checks

Old answers count edited requests returning the previous target value. Repeats reuse the same prompts. These are synthetic lookups with short integer answers.

| Functions | Pattern | Policy | Exact | Old answers |
|---:|---|---|---:|---:|
| 32 | lookup | stock-512 | 252/252 | 0 |
| 32 | lookup | extra-512 | 252/252 | 0 |
| 32 | mixed | stock-512 | 252/252 | 0 |
| 32 | mixed | extra-512 | 252/252 | 0 |
| 48 | lookup | stock-512 | 252/252 | 0 |
| 48 | lookup | extra-512 | 252/252 | 0 |
| 48 | mixed | stock-512 | 252/252 | 0 |
| 48 | mixed | extra-512 | 252/252 | 0 |
| 96 | lookup | stock-512 | 252/252 | 0 |
| 96 | lookup | extra-512 | 252/252 | 0 |
| 96 | mixed | stock-512 | 252/252 | 0 |
| 96 | mixed | extra-512 | 252/252 | 0 |
