# Does increasing both key and value precision eliminate failures?

After seeing the [stress test](flip-stress.md), we repeated its 45 schedules with F16 keys and values and default CUDA reductions. Each of the four selected prompts has the answer 100. Gains and losses compare with the published stock answers on the same schedules. Changed counts answers differing from the F16 unsplit reference for that prompt. These runs happened later and are excluded from timing comparisons.

| Prompt | Exact | Gains | Losses | Changed |
|---|---:|---:|---:|---:|
| original | 44/45 | 7 | 1 | 1/44 |
| heldout-011 | 45/45 | 8 | 0 | 0/44 |
| heldout-212 | 43/45 | 1 | 2 | 44/44 |
| rename | 45/45 | 0 | 0 | 0/44 |

[Rows](../results/flip/stress-kv16/rows.jsonl) · [Earlier precision test](flip-validation.md)
