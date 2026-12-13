# Does the checkpoint pay off when inference runs on the CPU?

The original [seven-request test](diagnostics.md) used four files of one length and GPU offload. This extension asks if the result holds on a CPU across three file lengths and when the source changes. Hardware and background load differ, so comparisons are paired within this extension only.

## Plan before scoring

- Compare stock-512 and extra-512 on the same seven requests. The primary outcome is total client wall time saved over all seven requests, including the uncached first request. Positive values favor extra-512. Expect a larger benefit on unchanged files than on files with edits.
- Generate 32, 48 and 96 functions with unique three-digit return values. At 32 functions the prompt should be shorter than the default 516-token checkpoint offset. At 96 functions an edit halfway through the file may invalidate both tail checkpoints.
- For each file, ask seven questions without history. In the mixed condition, requests four and six replace the preceding target's return value and repeat its question. The first edit is halfway through the file and the second is at the penultimate function. Changes persist. This compares two usage patterns, since the question sequence also changes.
- A block tests both policies on the same six sessions in the same shuffled order. Repeat that block with policy order reversed on identical inputs. Average the two paired savings within each file before taking the median across files of a given size. Report each size and usage pattern separately. The two orders are repeated measurements of one file.
- Use all complete two-block sets in the collection window. Exclude a trailing incomplete set regardless of its results. No early stopping based on observed speed or answers. Evaluate exact stripped answers including failures in timing. Check edits for repetition of the previous answer. These checks do not measure general coding ability.
- Secondary outcomes include cumulative savings by request, processed tokens, and order sensitivity. A sustained lead starts at the first request where cumulative savings become positive and stay positive through request seven. This is a retrospective description of these sessions.
- Run a single private server at a time with CUDA hidden, GPU layers disabled and the same pinned weights and C++ patch. Warm each process once. Other desktop workloads can compete for CPU and memory. The preliminary one-file CPU smoke test is excluded.
