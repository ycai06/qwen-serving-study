# Exchanging router scores at layer 2

The [one-float experiment](flip-edge.md) identified 20 positions where the two
backgrounds differ by one expert in their inferred top eight. On each background
we exchanged the two corresponding raw scores at one position at a time, then
at all 20 together. The backgrounds differ at position 13, channel 7 of
`linear_attn_out-0` by two float32 steps. All positions and IDs are zero-based.

- **Original** started at 5. 16/20 individual swaps changed the digit. Swapping all pairs together produced 1 (gap +3.6910).
- **+2 steps** started at 1. 4/20 individual swaps changed the digit. Swapping all pairs together produced 1 (gap +3.2685).
- **4/20** individual pairs changed the digit on both backgrounds.

At the earliest changed position (212), exchanging experts
159 and 75 moved the original gap from
-1.5972 to +0.1161. On the +2 background
the reverse exchange moved it from +3.0823 to +2.4208.

The gap is the first-token logit for 1 minus that for 5. Each change is relative
to the unswapped row on the same background. Expert IDs list the original
member first and the +2 member second. Both directions exchange the same IDs.

| Position | Expert IDs | Original digit | Gap | Change | +2 digit | Gap | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| None | — | 5 | -1.5972 | +0.0000 | 1 | +3.0823 | +0.0000 |
| 212 | 159 ↔ 75 | 1 | +0.1161 | +1.7132 | 1 | +2.4208 | -0.6614 |
| 447 | 224 ↔ 87 | 1 | +1.1586 | +2.7557 | 1 | +0.3810 | -2.7012 |
| 596 | 148 ↔ 177 | 1 | +3.0621 | +4.6593 | 1 | +2.1324 | -0.9499 |
| 670 | 87 ↔ 79 | 1 | +0.0911 | +1.6883 | 1 | +3.1985 | +0.1162 |
| 751 | 177 ↔ 75 | 5 | -1.3484 | +0.2487 | 1 | +0.0585 | -3.0238 |
| 757 | 204 ↔ 87 | 1 | +0.0658 | +1.6629 | 1 | +3.5991 | +0.5168 |
| 815 | 8 ↔ 134 | 1 | +2.0367 | +3.6339 | 5 | -0.1019 | -3.1842 |
| 819 | 168 ↔ 41 | 5 | -2.7872 | -1.1900 | 1 | +0.1170 | -2.9653 |
| 916 | 166 ↔ 196 | 1 | +0.8680 | +2.4652 | 1 | +3.0127 | -0.0695 |
| 923 | 148 ↔ 159 | 5 | -0.3332 | +1.2640 | 1 | +3.0536 | -0.0287 |
| 926 | 101 ↔ 173 | 1 | +2.7224 | +4.3196 | 1 | +4.9095 | +1.8272 |
| 1004 | 95 ↔ 206 | 1 | +1.4038 | +3.0010 | 1 | +0.2227 | -2.8595 |
| 1032 | 64 ↔ 91 | 5 | -0.6944 | +0.9028 | 1 | +2.4831 | -0.5991 |
| 1055 | 74 ↔ 178 | 1 | +2.0013 | +3.5985 | 1 | +0.1357 | -2.9465 |
| 1109 | 87 ↔ 233 | 1 | +0.1381 | +1.7353 | 1 | +0.4121 | -2.6702 |
| 1152 | 84 ↔ 85 | 1 | +2.4324 | +4.0296 | 1 | +2.3778 | -0.7044 |
| 1269 | 243 ↔ 238 | 1 | +1.0223 | +2.6194 | 5 | -0.0877 | -3.1699 |
| 1278 | 134 ↔ 238 | 1 | +1.8196 | +3.4168 | 5 | -1.7364 | -4.8187 |
| 1297 | 238 ↔ 119 | 1 | +1.6842 | +3.2814 | 5 | -0.4371 | -3.5194 |
| 1347 | 41 ↔ 218 | 1 | +0.4803 | +2.0774 | 1 | +2.0355 | -1.0467 |
| All | — | 1 | +3.6910 | +5.2881 | 1 | +3.2685 | +0.1863 |

## Scope

The collector checked the pre-swap layer-2 logits against the corresponding
capture on every request. Unswapped first-token logits matched both captures.
The archived pair values show the rank reversal. Rechecking every top-eight
membership requires the full router dumps. With the captures available, run
`python3 flip_router_report.py --check --edge-dumps runs/edge` to verify all
positions, IDs and paired scores against the hashed tensors.

Swapping two logits preserves their multiset. In exact arithmetic softmax
permutes the corresponding probabilities and preserves the sorted top-eight
probabilities. The set comparison uses raw logits. We did not capture rounded
probabilities, actual dispatched expert IDs or downstream route changes in
this sweep. A digit change therefore measures sensitivity to the intervention
through the rest of the model. It cannot isolate an expert's contribution.

These are 44 one-token requests in fixed order on one process with zero cache
reuse, one trial per condition on a selected prompt. The 20 positions share
the same computation. Counts describe this sweep only. The combined intervention
retains the background's other activations and need not reproduce the opposite
background or equal the sum of individual effects.

[Collector](../flip_router.py) · [Pairs](../results/flip/router/routes.json) · [Responses](../results/flip/router/rows.jsonl) · [Configuration](../results/flip/router/config.json)
