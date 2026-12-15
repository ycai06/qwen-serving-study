# Do the same answers survive cache reuse?

28 pairs of expressions for each of three CPython excerpts. All policies see the same pairs. Each follow-up has a separate uncached copy under the same policy. A grammar permits only signed decimal integers. We compare the full stripped response against the Python result. [Design](placement-protocol.md) · [Generator](../transfer.py) · [Trials](../results/transfer/trials.jsonl)

## Follow-up accuracy and disagreement

Across 84 distinct follow-up prompts, 336 policy comparisons yielded 53 correct cached answers and 50 correct controls. Of 136 changes, 20 helped, 17 hurt and 99 left both answers wrong. Even without reuse, the policies disagreed on 63 of 84 question instances. These comparisons reuse prompts across policies.

Changed counts different strings. Helped means only the cached answer was correct. Hurt means only the uncached answer was correct. Both answers can differ and still be wrong. Old counts a cached answer matching the previous question’s label, which can also occur by chance.

| Module | Policy | Cached exact | Uncached exact | Changed | Helped | Hurt | Old |
|---|---|---:|---:|---:|---:|---:|---:|
| statistics | stock | 6/28 | 5/28 | 9 | 2 | 1 | 2 |
| statistics | extra | 3/28 | 4/28 | 14 | 1 | 2 | 0 |
| statistics | shift68 | 4/28 | 2/28 | 11 | 4 | 2 | 2 |
| statistics | shift32 | 5/28 | 4/28 | 10 | 2 | 1 | 0 |
| heapq | stock | 3/28 | 3/28 | 12 | 1 | 1 | 0 |
| heapq | extra | 3/28 | 5/28 | 11 | 0 | 2 | 0 |
| heapq | shift68 | 3/28 | 4/28 | 11 | 1 | 2 | 0 |
| heapq | shift32 | 4/28 | 6/28 | 14 | 1 | 3 | 0 |
| textwrap | stock | 5/28 | 5/28 | 10 | 2 | 2 | 4 |
| textwrap | extra | 6/28 | 4/28 | 12 | 2 | 0 | 2 |
| textwrap | shift68 | 6/28 | 2/28 | 13 | 4 | 0 | 5 |
| textwrap | shift32 | 5/28 | 6/28 | 9 | 0 | 1 | 1 |

The same excerpts recur across trials. The cached request always precedes its uncached control. Token batching, execution order and numerical differences can all affect the result. These observations do not identify a cache correctness defect.

## Repeating one synthetic failure

In the published position sweep, file 27 at distance 37 produced 59 instead of 100 on the stock uncached prime. This separate probe repeats the exact prompt without a grammar in each block. Only one distinct example is represented. The prime asks for item_59(), whose return value is 100. All primes start without cache reuse.

| Policy | Prime correct | Prime returned 59 | Cached follow-up correct |
|---|---:|---:|---:|
| stock | 0/28 | 28 | 28/28 |
| extra | 28/28 | 0 | 28/28 |
| shift68 | 28/28 | 0 | 28/28 |
| shift32 | 28/28 | 0 | 28/28 |
