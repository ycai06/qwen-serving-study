# Moving the last checkpoint

## Questions and decision rules

1. Replay all 36 blocks of the [CPU study](cpu-protocol.md) with the pinned CUDA configuration and original binary. Keep the prompts, labels, order and file-level estimator fixed. Compare the earliest sustained lead and total time saved within each setup. The runs occurred on different days, so hardware effects cannot be isolated.
2. Can we keep the 516-token fallback and move the four-token checkpoint instead of adding another split? Compare stock (516, 4), extra (516, 68, 4), shift68 (516, 68) and shift32 (516, 32) in one instrumented binary with a 512-token microbatch. All offsets are measured from the end of the prime. Check actual positions in the traces.

## Position sweep

Each block uses one new random 96-function file. Each trial primes a fresh prompt, then sends one cached follow-up. Each value edit changes the answer and repeats the question. Sweep distances of 1, 2, 3, 4, 5, 6, 12, 35, 36, 37 and 48 functions from the end, counting the last function as 1. Include an unchanged file with a new question and an exact repeat. The repeat can expose the cost of losing the four-token checkpoint. Ask an uncached copy of each follow-up in a separate pass after the stock trials. Use exact integer grading and report all errors, including old answers and disagreements with uncached output.

The primary endpoint is paired total wall time saved over two requests versus stock for each workload. Also report follow-up savings and processed tokens. Expect shift68 to reduce short-edit work with fewer batch boundaries than extra. Shift32 could trade coverage for smaller replay. Expect no token benefit for edits outside the moved checkpoint. No timing-based trial exclusions. These are prototype policies, and a faster overall mean across an arbitrary blend of edits would not establish a universal winner.

Use four balanced orders (ABDC, BCAD, CDBA, DACB) with one new file per order. Shuffle case order once per file and reuse it across policies. Target 64 files, keeping only whole four-file cycles if interrupted. A file is the unit of analysis for each distance. Report paired medians and counts, including trials with incorrect answers. Keep the main replay, position sweep and any subsequent exploratory work separate.

## Exploratory transfer and failure replay

After reviewing the first 40 sweep files, repeat file 27 at distance 37 in each exploratory block. One stock prime returned 59 instead of 100. Keep the original prompt and unconstrained decoding. Count repetitions as repeated observations of one case.

Separately, vary the expressions after the three frozen CPython excerpts. Use the signed-integer grammar on both requests and on an uncached copy of each follow-up under **each** policy. Compute labels by calling the standard library directly. Each pair has different before and after labels. Record exact answers, changes relative to uncached answers, and which changes help or hurt. These tasks test answer sensitivity under different execution paths. The exact source code repeats across expressions, and a disagreement alone cannot establish a cache bug.

Use the same four-policy order schedule. Collect through the remaining research window and analyze only complete four-block cycles. Keep the probes separate from the preplanned sweep.

## Build and trace checks

The placement binary came from a separate checkout of the same pinned revision. The original replay and the placement sweep use different patches. The recorded binary digest covers the executable. The server logic resides in a shared library. The library hashes below were collected from the local build directories after the replay and during the sweep. They document those artifacts without proving that every loaded dependency was identical. Future placement runs record the server library digest at startup.

```text
6aac25fb91e0fd973ae5fa427791acc4b4a42194c5b096a06673a3aba0dbe16b  build/bin/libllama-server-impl.so
de170b9ab76e476f5619ba2cce00f46cf49cf45e9ab3d62ae741b7e4a368b784  placement-build/bin/libllama-server-impl.so
```

For this fixed-length sweep, the report checks the actual prime positions, the shared prefix, and the restored state. The newest usable position is at or before the shared prefix and leaves at least one input token to process. This rule describes the measured server path for these prompts. The general server also handles other cache and model configurations.

## Final sample

The hybrid replay completed all 36 blocks. The placement sweep completed all 64 files, 3,328 two-request trials and 832 single-request controls. The exploratory run stopped at the December 15, 2026 09:45 UTC cutoff with 472 recorded trial rows. The first 448 rows formed seven complete four-block cycles. The trailing 24 rows lacked the full set of orders and were excluded. Each retained transfer row contains a prime, a cached follow-up and an uncached control. Together the three archives contain 11,856 measured requests, excluding warm-ups. The 112 repetitions of the selected synthetic pair across policies are included in that count and excluded from the CPython accuracy table.
