# Does the wrong answer follow the name or the position?

The original has the same number in its identifier and its zero-based position. We selected all seven schedules that previously returned 59. For each one, we swapped the target name with another two-digit name and updated the question, leaving values in place. Separately we moved the complete definition by exchanging it with another, leaving the question unchanged. Each sweep covers every other two-digit identifier from 10 through 95.

The expected answer is always 100. All requests process 1,381 tokens with checkpoint writes and reuse disabled. Rows are repeated interventions on one selected file. A matching number describes the text and cannot establish an internal copying mechanism.

| Change | Correct | Suffix only | Index only | Both | Other |
|---|---:|---:|---:|---:|---:|
| original | 0 | 0 | 0 | 7 | 0 |
| name | 591 | 2 | 0 | 0 | 2 |
| position | 588 | 6 | 0 | 0 | 1 |

## Every miss

Offsets count tokens from the end. Stock has no added split.

| Offset | Name suffix | Index | Answer | Matches |
|---|---:|---:|---|---|
| stock | 59 | 55 | `59` | suffix |
| stock | 81 | 59 | `81` | suffix |
| stock | 59 | 59 | `59` | both |
| stock | 59 | 30 | `59` | suffix |
| 6 | 59 | 59 | `59` | both |
| 6 | 60 | 59 | `593` | other |
| 7 | 59 | 59 | `59` | both |
| 12 | 59 | 40 | `593` | other |
| 12 | 89 | 59 | `89` | suffix |
| 12 | 63 | 59 | `583` | other |
| 12 | 59 | 59 | `59` | both |
| 12 | 59 | 67 | `59` | suffix |
| 12 | 59 | 68 | `59` | suffix |
| 12 | 59 | 80 | `59` | suffix |
| 64 | 59 | 59 | `59` | both |
| 64 | 59 | 58 | `59` | suffix |
| 96 | 59 | 59 | `59` | both |
| 112 | 59 | 59 | `59` | both |

[Runner](../flip_identity.py) · [Rows](../results/flip/identity/rows.jsonl)
