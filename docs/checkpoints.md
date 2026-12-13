# Which checkpoint does Qwen restore?

115 measured two-turn trials. Every configuration uses the same 23 cases, split between two runs in reverse configuration order. Each trial starts with an uncached prime. Times below are medians in milliseconds. [Protocol](protocol.md) · [Raw traces](../results/checkpoints/trials.jsonl)

## Timing and correctness by edit type

Processed includes new input. Replayed counts only unchanged tokens processed again. Two-turn time sums both requests within a trial before taking the median. A win means a shorter follow-up than the matched stock-512 case.

### New question, unchanged code

| Policy | Processed | Replayed | Prime | Follow-up | Two turns | Exact | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock-512 | 516 | 504.5 | 1480 | 784 | 2270 | 8/8 | — |
| stock-256 | 260 | 248.5 | 1878 | 703 | 2582 | 8/8 | 8/8 |
| stock-128 | 132 | 120.5 | 2830 | 639 | 3502 | 8/8 | 8/8 |
| replace-512 | 68 | 56.5 | 1783 | 587 | 2356 | 8/8 | 8/8 |
| extra-512 | 68 | 56.5 | 1831 | 578 | 2425 | 8/8 | 8/8 |

### New question and an earlier code change

| Policy | Processed | Replayed | Prime | Follow-up | Two turns | Exact | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock-512 | 516 | 272 | 1501 | 807 | 2308 | 6/6 | — |
| stock-256 | 260 | 86.5 | 1862 | 738 | 2635 | 6/6 | 4/6 |
| stock-128 | 696 | 452 | 2937 | 2801 | 5755 | 6/6 | 0/6 |
| replace-512 | 696 | 452 | 1759 | 1670 | 3451 | 6/6 | 0/6 |
| extra-512 | 516 | 272 | 1824 | 1161 | 2989 | 6/6 | 0/6 |

### Changed answer, same question

| Policy | Processed | Replayed | Prime | Follow-up | Two turns | Exact | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock-512 | 516 | 174 | 1481 | 800 | 2281 | 6/6 | — |
| stock-256 | 695 | 240 | 1894 | 1768 | 3641 | 6/6 | 2/6 |
| stock-128 | 695 | 112 | 2914 | 2847 | 5765 | 6/6 | 2/6 |
| replace-512 | 695 | 48 | 1803 | 1663 | 3438 | 6/6 | 2/6 |
| extra-512 | 516 | 48 | 1844 | 1154 | 2980 | 6/6 | 2/6 |

### CPython excerpts

| Policy | Processed | Replayed | Prime | Follow-up | Two turns | Exact | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock-512 | 519 | 490 | 1882 | 1348 | 3229 | 0/3 | — |
| stock-256 | 263 | 234 | 2401 | 1218 | 3547 | 0/3 | 3/3 |
| stock-128 | 135 | 106 | 3433 | 1069 | 4502 | 0/3 | 3/3 |
| replace-512 | 71 | 42 | 1964 | 947 | 2911 | 0/3 | 3/3 |
| extra-512 | 71 | 42 | 2381 | 948 | 3311 | 0/3 | 3/3 |

## Does the extra checkpoint recover its setup cost?

Each saving is stock-512 time minus extra-512 time for the same case. Positive values favor the extra checkpoint. We take the median after subtracting, so these values can differ from the difference between the medians above. Wins count strictly faster cases regardless of correctness.

| Workload | Follow-up saving (ms) | Follow-up wins | Two-turn saving (ms) | Two-turn wins |
|---|---:|---:|---:|---:|
| New question, unchanged code | +208 | 8/8 | -164 | 0/8 |
| New question and an earlier code change | -343 | 0/6 | -677 | 0/6 |
| Changed answer, same question | -361 | 2/6 | -694 | 0/6 |
| CPython excerpts | +382 | 3/3 | -107 | 0/3 |

The CPython timings include truncated answers. For longer sessions on unchanged files, see the [separate seven-request experiment](diagnostics.md).

## Inspect a matched trace

The same question about function 19 appears in every arm. Offsets count tokens from the start of the prime.

| Policy | Prime tokens | Saved positions | Shared | Restored | Replayed | New suffix |
|---|---:|---|---:|---:|---:|---:|
| stock-512 | 709 | 13, 193, 705 | 697 | 193 | 504 | 12 |
| stock-256 | 709 | 13, 449, 705 | 697 | 449 | 248 | 12 |
| stock-128 | 709 | 13, 577, 705 | 697 | 577 | 120 | 12 |
| replace-512 | 709 | 13, 641, 705 | 697 | 641 | 56 | 12 |
| extra-512 | 709 | 13, 193, 641, 705 | 697 | 641 | 56 | 12 |

## Memory and edited answers

Checkpoint payload is the median sum of sizes saved during a suffix prime. RSS is the largest process high-water mark, including mapped files. GPU is the largest post-case sample for the server process. All memory columns use MiB.

| Policy | Saved payload | Host RSS | GPU sample | Edited exact | Uncached exact | Responses differ | Old value repeated¹ |
|---|---:|---:|---:|---:|---:|---:|---:|
| stock-512 | 189.3 | 26205 | 10514 | 12/12 | 12/12 | 0 | 0/6 |
| stock-256 | 189.3 | 26197 | 10456 | 12/12 | 12/12 | 0 | 0/6 |
| stock-128 | 189.3 | 26195 | 10434 | 12/12 | 12/12 | 0 | 0/6 |
| replace-512 | 189.3 | 26210 | 10514 | 12/12 | 12/12 | 0 | 0/6 |
| extra-512 | 252.4 | 26273 | 10510 | 12/12 | 12/12 | 0 | 0/6 |

¹ Only the six edits with an unchanged question have an old answer to that question. Each of the twelve edited prompts per policy also has an uncached reference.

## Every failed follow-up

Exact grading strips surrounding whitespace. The token budget is 16. A length stop can prevent the final number from appearing.

| Policy | Case | Expected | Response | Stop |
|---|---|---:|---|---|
| stock-512 | heapq | 4 | `We are given a Python function 'nsmallest' from the standard library (` | length |
| stock-512 | statistics | 24 | `We are given a Python function 'quantiles' from the standard library (likely` | length |
| stock-256 | heapq | 4 | `We are given a Python function 'nsmallest' from the standard library (` | length |
| stock-256 | statistics | 24 | `We are given a Python function 'quantiles' from the standard library (likely` | length |
| replace-512 | heapq | 4 | `We are given a Python function 'nsmallest' from the standard library (` | length |
| replace-512 | statistics | 24 | `Let me trace through the 'quantiles' function with the given inputs. ↵  ↵ ` | length |
| stock-128 | heapq | 4 | `We are given a Python function 'nsmallest' from the standard library (` | length |
| stock-128 | statistics | 24 | `Let me trace through the 'quantiles' function with the given inputs. ↵  ↵ ` | length |
| extra-512 | heapq | 4 | `We are given a Python function 'nsmallest' from the standard library (` | length |
| extra-512 | statistics | 24 | `Let me trace through the 'quantiles' function with the given inputs. ↵  ↵ ` | length |
| extra-512 | textwrap | 18 | `Let me trace through this step by step. ↵  ↵ **Step 1: '` | length |
| stock-128 | textwrap | 18 | `Looking at this step by step: ↵  ↵ **Step 1: 'dedent` | length |
| replace-512 | textwrap | 18 | `**30** ↵  ↵ Here's the step-by-step evaluation: ↵  ↵ 1.` | length |
| stock-256 | textwrap | 18 | `Let me trace through this step by step. ↵  ↵ **Step 1: '` | length |
| stock-512 | textwrap | 18 | `Let me trace through this step by step. ↵  ↵ **Step 1: '` | length |
