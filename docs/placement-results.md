# Moving the final checkpoint

64 random 96-function files, 3,328 matched two-request trials and 832 uncached controls. Each prime has 1,381 tokens. The GPU, driver and memory reported by nvidia-smi were NVIDIA GeForce RTX 5080, 595.112.07, 16303 MiB. Other desktop workloads shared this machine. [Design](placement-protocol.md) · [Patch](../patches/placement.patch) · [Configuration](../results/placement/config.json) · [Trials](../results/placement/trials.jsonl)

## How much time did each policy save?

For each file, subtract the variant’s total time from stock time, including the uncached first request. Cells show median milliseconds saved and the number of faster files in parentheses. Positive values favor the variant. Distance 1 edits the last function. Question changes only the requested function. Repeat resends an identical prompt.

| Distance from end | Stock total (ms) | Extra | Shift 68 | Shift 32 |
|---|---:|---:|---:|---:|
| repeat | 4198 | -705 (4/64) | -1382 (1/64) | -1142 (1/64) |
| question | 5333 | -402 (6/64) | -264 (9/64) | -40 (26/64) |
| 1 | 5306 | -386 (10/64) | -234 (16/64) | -14 (28/64) |
| 2 | 5328 | -412 (6/64) | -226 (9/64) | -1032 (0/64) |
| 3 | 5307 | -387 (7/64) | -240 (6/64) | -1075 (0/64) |
| 4 | 5337 | -362 (7/64) | -204 (14/64) | -1035 (1/64) |
| 5 | 5356 | -1342 (1/64) | -1220 (0/64) | -1038 (0/64) |
| 6 | 5312 | -1388 (0/64) | -1280 (0/64) | -1047 (0/64) |
| 12 | 5304 | -1407 (0/64) | -1320 (0/64) | -1072 (0/64) |
| 35 | 5331 | -1367 (0/64) | -1217 (0/64) | -1045 (0/64) |
| 36 | 5321 | -1379 (0/64) | -1276 (0/64) | -1038 (1/64) |
| 37 | 7553 | -1394 (0/64) | -1250 (1/64) | -1016 (0/64) |
| 48 | 7520 | -1442 (0/64) | -1243 (0/64) | -1038 (0/64) |

## Follow-up savings alone

Median paired milliseconds saved, excluding the prime. The stock column gives absolute time.

| Distance | Stock (ms) | Extra | Shift 68 | Shift 32 |
|---|---:|---:|---:|---:|
| repeat | 352 | -3 | -737 | -631 |
| question | 1473 | +312 | +377 | +491 |
| 1 | 1474 | +307 | +383 | +491 |
| 2 | 1473 | +307 | +387 | -528 |
| 3 | 1473 | +310 | +383 | -537 |
| 4 | 1480 | +317 | +385 | -522 |
| 5 | 1483 | -689 | -619 | -521 |
| 6 | 1478 | -687 | -626 | -532 |
| 12 | 1469 | -685 | -635 | -532 |
| 35 | 1484 | -681 | -618 | -533 |
| 36 | 1483 | -695 | -623 | -524 |
| 37 | 3710 | -716 | -637 | -530 |
| 48 | 3694 | -723 | -641 | -548 |

## Input tokens processed on the follow-up

Counts include unchanged and new tokens. When files differ, parentheses show the number of files at each token count.

| Distance | Stock | Extra | Shift 68 | Shift 32 |
|---|---:|---:|---:|---:|
| repeat | 4 | 4 | 68 | 32 |
| question | 516 | 68 | 68 | 32 |
| 1 | 516 | 68 | 68 | 32 |
| 2 | 516 | 68 | 68 | 32 (1), 516 (63) |
| 3 | 516 | 68 | 68 | 516 |
| 4 | 516 | 68 | 68 | 516 |
| 5 | 516 | 516 | 516 | 516 |
| 6 | 516 | 516 | 516 | 516 |
| 12 | 516 | 516 | 516 | 516 |
| 35 | 516 | 516 | 516 | 516 |
| 36 | 516 | 516 | 516 | 516 |
| 37 | 1368 | 1368 | 1368 | 1368 |
| 48 | 1368 | 1368 | 1368 | 1368 |

## What the server saved

All prime positions are checked against the traces. Payload sums serialized checkpoint sizes within a prime. It does not measure peak device memory.

| Policy | Saved positions | Median payload (MiB) | Median prime (ms) |
|---|---|---:|---:|
| stock | 13, 865, 1377 | 189.3 | 3850 |
| extra | 13, 865, 1313, 1377 | 252.4 | 4544 |
| shift68 | 13, 865, 1313 | 189.3 | 4480 |
| shift32 | 13, 865, 1349 | 189.3 | 4376 |

## Exact integer checks

Stock uncached follow-ups scored 831/832. Each policy is compared with the same uncached response. Old answers count value edits only. Questions share source files and many labels repeat. These checks cover lookup behavior only.

| Policy | Prime exact | Follow-up exact | Old answers | Different from uncached |
|---|---:|---:|---:|---:|
| stock | 831/832 | 831/832 | 0/704 | 0 |
| extra | 832/832 | 832/832 | 0/704 | 1 |
| shift68 | 832/832 | 832/832 | 0/704 | 1 |
| shift32 | 832/832 | 831/832 | 0/704 | 0 |

- File 27, stock, distance 37. Prime returned `59` (expected `100`), follow-up returned `955` (expected `955`), stock control returned `955`.
- File 44, stock, distance 2. Prime returned `305` (expected `305`), follow-up returned `845` (expected `725`), stock control returned `845`.
- File 44, extra, distance 2. Prime returned `305` (expected `305`), follow-up returned `725` (expected `725`), stock control returned `845`.
- File 44, shift68, distance 2. Prime returned `305` (expected `305`), follow-up returned `725` (expected `725`), stock control returned `845`.
- File 44, shift32, distance 2. Prime returned `305` (expected `305`), follow-up returned `845` (expected `725`), stock control returned `845`.
