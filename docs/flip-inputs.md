# What changes the answer to item_59()?

The selected file asks for the value returned by `item_59()`, which is 100. Its name and zero-based position both contain 59. We varied the identifier, location and return value independently, then repeated the design with 95 new distractor values. All requests processed 1,381 tokens without reuse.

## Does asking for scores change the original answer?

Each policy received the original prompt once without scores and once in the shuffled scored run. Ranks refer to the first generated token. The gap is log P(1) − log P(5) in natural log units. A positive gap favors 1 over 5. These scores describe the first digit only. The scored request also explicitly disables backend sampling.

| Policy | Without scores | With scores | Rank of 1 | Rank of 5 | Gap |
|---|---:|---:|---:|---:|---:|
| stock | 59 | 59 | 2 | 1 | -1.597 |
| extra | 100 | 100 | 1 | 2 | +2.449 |
| shift32 | 100 | 100 | 1 | 2 | +1.522 |
| shift68 | 100 | 100 | 1 | 2 | +4.116 |

Both runs returned the same answer for 4 of 4 policies.

## Changing the name or moving the definition

These stock requests all target a function returning 100. Renaming swaps the identifiers 59 and 41 and updates the question. Moving swaps the entire target definition with the one at position 27. The replica changes only the other return values in this comparison.

| Change | Name | Position | Answer | Rank of 1 | Rank of 5 | Gap |
|---|---|---:|---:|---:|---:|---:|
| None | `item_59` | 59 | 59 | 2 | 1 | -1.597 |
| Rename | `item_41` | 59 | 100 | 1 | 3 | +7.719 |
| Move | `item_59` | 27 | 100 | 1 | 2 | +6.443 |
| Rename and move | `item_41` | 27 | 100 | 1 | 2 | +4.510 |
| New distractors | `item_59` | 59 | 100 | 1 | 4 | +11.388 |

Stock returned `59` on the selected prompt, `100` after renaming alone and `100` after moving alone. The correct answer remained 100 in all three cases.

## All scored requests

Each cell shows the answer followed by the rank of the expected first digit in parentheses. A rank of 1 does not guarantee the remaining digits. Ranks beyond the top 10 are unknown and a missing gap is shown as a dash.

| Background | Name | Position | Expected | Stock | Extra | Shift 32 | Shift 68 |
|---|---|---:|---:|---:|---:|---:|---:|
| Selected | `item_59` | 59 | 100 | 59 (2) | 100 (1) | 100 (1) | 100 (1) |
| Selected | `item_41` | 59 | 100 | 100 (1) | 100 (1) | 100 (1) | 100 (1) |
| Selected | `item_59` | 27 | 100 | 100 (1) | 100 (1) | 100 (1) | 100 (1) |
| Selected | `item_41` | 27 | 100 | 100 (1) | 100 (1) | 100 (1) | 100 (1) |
| Selected | `item_59` | 59 | 101 | 101 (1) | 101 (1) | 101 (1) | 101 (1) |
| Selected | `item_41` | 59 | 101 | 101 (1) | 101 (1) | 101 (1) | 101 (1) |
| Selected | `item_59` | 27 | 101 | 101 (1) | 101 (1) | 101 (1) | 101 (1) |
| Selected | `item_41` | 27 | 101 | 101 (1) | 101 (1) | 101 (1) | 101 (1) |
| Selected | `item_59` | 59 | 955 | 955 (1) | 955 (1) | 955 (1) | 955 (1) |
| Selected | `item_41` | 59 | 955 | 955 (1) | 955 (1) | 955 (1) | 955 (1) |
| Selected | `item_59` | 27 | 955 | 955 (1) | 955 (1) | 955 (1) | 955 (1) |
| Selected | `item_41` | 27 | 955 | 955 (1) | 955 (1) | 955 (1) | 955 (1) |
| Replica | `item_59` | 59 | 100 | 100 (1) | 100 (1) | 100 (1) | 100 (1) |
| Replica | `item_41` | 59 | 100 | 100 (1) | 100 (1) | 100 (1) | 100 (1) |
| Replica | `item_59` | 27 | 100 | 100 (1) | 100 (1) | 100 (1) | 100 (1) |
| Replica | `item_41` | 27 | 100 | 100 (1) | 100 (1) | 100 (1) | 100 (1) |
| Replica | `item_59` | 59 | 101 | 101 (1) | 101 (1) | 101 (1) | 101 (1) |
| Replica | `item_41` | 59 | 101 | 101 (1) | 101 (1) | 101 (1) | 101 (1) |
| Replica | `item_59` | 27 | 101 | 101 (1) | 101 (1) | 101 (1) | 101 (1) |
| Replica | `item_41` | 27 | 101 | 101 (1) | 101 (1) | 101 (1) | 101 (1) |
| Replica | `item_59` | 59 | 955 | 955 (1) | 955 (1) | 955 (1) | 955 (1) |
| Replica | `item_41` | 59 | 955 | 955 (1) | 955 (1) | 955 (1) | 955 (1) |
| Replica | `item_59` | 27 | 955 | 955 (1) | 955 (1) | 955 (1) | 955 (1) |
| Replica | `item_41` | 27 | 955 | 955 (1) | 955 (1) | 955 (1) | 955 (1) |

95 of 96 scored answers matched the expected integer exactly.

## Limits

The 24 variants share just two source backgrounds. One was selected because stock had already failed on it. Each scored cell is a single observation. Policy and request order differ, and the unscored check always runs first. The scores help locate a change in the output distribution but cannot establish a copying rule, a numerical cause or a population error rate.

[Prompts](../flip_inputs.py) · [Runner](../flip_bench.py) · [Configuration](../results/flip/inputs/config.json) · [Rows](../results/flip/inputs/rows.jsonl)
