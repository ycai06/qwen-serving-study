# Moving the last checkpoint

## Questions and decision rules

1. Replay all 36 blocks of the [CPU study](cpu-protocol.md) with the pinned CUDA configuration and original binary. Keep the prompts, labels, order and file-level estimator fixed. Compare the earliest sustained lead and total time saved within each setup. The runs occurred on different days, so hardware effects cannot be isolated.
2. Can we keep the 516-token fallback and move the four-token checkpoint instead of adding another split? Compare stock (516, 4), extra (516, 68, 4), shift68 (516, 68) and shift32 (516, 32) in one instrumented binary with a 512-token microbatch. All offsets are measured from the end of the prime. Check actual positions in the traces.

## Position sweep

Each block uses one new random 96-function file. Each trial primes a fresh prompt, then sends one cached follow-up. Each value edit changes the answer and repeats the question. Sweep distances of 1, 2, 3, 4, 5, 6, 12, 35, 36, 37 and 48 functions from the end, counting the last function as 1. Include an unchanged file with a new question and an exact repeat. The repeat can expose the cost of losing the four-token checkpoint. Ask an uncached copy of each follow-up in a separate pass after the stock trials. Use exact integer grading and report all errors, including old answers and disagreements with uncached output.

The primary endpoint is paired total wall time saved over two requests versus stock for each workload. Also report follow-up savings and processed tokens. Expect shift68 to reduce short-edit work with fewer batch boundaries than extra. Shift32 could trade coverage for smaller replay. Expect no token benefit for edits outside the moved checkpoint. No timing-based trial exclusions. These are prototype policies, and a faster overall mean across an arbitrary blend of edits would not establish a universal winner.

Use four balanced orders (ABDC, BCAD, CDBA, DACB) with one new file per order. Shuffle case order once per file and reuse it across policies. Target 64 files, keeping only whole four-file cycles if interrupted. A file is the unit of analysis for each distance. Report paired medians and counts, including trials with incorrect answers. Keep the main replay, position sweep and any subsequent exploratory work separate.
