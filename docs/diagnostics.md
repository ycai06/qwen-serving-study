# Does the extra checkpoint pay for itself?

These two exploratory checks were designed after seeing the first two-turn results. They use the same instrumented build and runtime settings as the [main study](protocol.md).

## One file, seven requests

Four different random modules each receive one uncached request and six sequential follow-ups. All turns send the source plus the current question. No history is appended. Times below include the first request. The two policies run in opposite order across two blocks. Each row compares cumulative sums within the same four modules.

| Follow-ups so far | Stock median, s | Extra median, s | Median paired saving, s | Extra faster |
|---:|---:|---:|---:|---:|
| 0 | 1.536 | 1.931 | -0.392 | 0/4 |
| 1 | 2.350 | 2.516 | -0.186 | 0/4 |
| 2 | 3.169 | 3.123 | +0.010 | 2/4 |
| 3 | 3.959 | 3.709 | +0.211 | 4/4 |
| 4 | 4.747 | 4.321 | +0.393 | 4/4 |
| 5 | 5.547 | 4.893 | +0.597 | 4/4 |
| 6 | 6.362 | 5.482 | +0.815 | 4/4 |

### Exact answers and replay behavior

- stock-512 scored 28/28. Follow-ups processed 516 tokens.
- extra-512 scored 28/28. Follow-ups processed 68 tokens.

The crossover depends on workload, setup time and hardware. Four matched modules are enough to inspect those runs individually. [Session data](../results/checkpoints/sessions.jsonl)

## Does forcing an integer fix the library examples?

The first study used a 16-token limit. Some responses started explaining the code and ran out of room. This diagnostic repeats the same [three expressions](holdout.md) with and without an integer grammar. The rule accepts signed decimal integers and has no answer key. Each pair gets a new prime and an uncached copy of the follow-up. Free text runs first in every pair.

| Policy | Module | Format | Expected | Cached response | Uncached response |
|---|---|---|---:|---|---|
| stock-512 | statistics | free | 24 | other (length) | other (length) |
| stock-512 | statistics | integer | 24 | 23 | 31 |
| stock-512 | textwrap | free | 18 | other (length) | other (length) |
| stock-512 | textwrap | integer | 18 | 19 | 19 |
| stock-512 | heapq | free | 4 | other (length) | other (length) |
| stock-512 | heapq | integer | 4 | 2 | 2 |
| extra-512 | statistics | free | 24 | other (length) | other (length) |
| extra-512 | statistics | integer | 24 | 23 | 17 |
| extra-512 | textwrap | free | 18 | other (length) | other (length) |
| extra-512 | textwrap | integer | 18 | 19 | 5 |
| extra-512 | heapq | free | 4 | other (length) | other (length) |
| extra-512 | heapq | integer | 4 | 2 | 2 |

A well-formed integer can still be wrong. Repeated runs of these examples do not increase the number of distinct questions. [Full responses](../results/checkpoints/format.jsonl)
