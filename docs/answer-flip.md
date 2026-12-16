# Why did stock answer 59 when the code says 100?

**The checkpoint policy changed how the GPU evaluated the fresh prompt.** A different batch boundary changed the order of floating-point additions in a quantized matrix multiply. Tiny differences in the first layer were enough to change which digit won before sampling. This explains how the same input can produce either answer with zero cache reuse.

The strongest practical result is also a warning. Making CUDA finish each affected output tile in one block gave `100` on **64 of 64** replays. On **1,024 new files** it lost four answers that stock got right and gained none. I would keep the default and use the patch to diagnose sensitivity.

[Reproduce](flip-reproduce.md) · [Protocol](flip-protocol.md) · [Measurements](../results/flip) · [Opt-in patch](../patches/mmq-no-split-k.patch)

## What exactly failed?

File 27 of the [placement study](placement-results.md) contains 96 functions. Its question asks what this one returns.

```python
def item_59():
    return 100
```

The original stock replay answered `59` on all 28 attempts. The full prompt is recoverable with `python3 -c 'from flip_inputs import examples; print(examples()[0]["prompt"])'`. These experiments use Qwen4-35B-A3B on an RTX 5080 with 27 expert layers on CPU, Q8_0 keys and values, one slot, greedy decoding and llama.cpp b12977. Stock denotes the default policy on the indicated study build. Different probes use different binaries.

### The decision changed before sampling

Each run processed all 1,381 prompt tokens. The server reported zero reused tokens and no checkpoint restore. The gap below is the raw score for the first digit `1` minus the score for `5`. The two digits traded first and second place.

| Schedule | Prompt tokens per server call | Gap with writes | Gap without writes | Full answer either way |
|---|---|---:|---:|---:|
| Stock | 13 + 852 + 512 + 4 | −1.59716 | −1.59716 | 59 |
| Extra | 13 + 852 + 448 + 64 + 4 | +2.44915 | +2.44915 | 100 |

Suppressing writes kept the call boundaries intact. Simply turning checkpointing off also changes those boundaries, which would confound this test. Both schedules subdivide the 852-token call internally. Even with no reuse, attention still uses key and value buffers within this request. [All 66 plain and scored comparisons](flip-controls.md) agreed on the answer.

### From a changed boundary to a changed digit

1. **Find a difference with equal inputs.** At prompt position 865 the GPU saw 512 token columns under stock and 448 under extra. In the first layer's attention projection (`blk.0.ssm_out.weight`), the first 448 input rows were identical down to the last bit. The CUDA kernel chose tiles 128 versus 112 columns wide. Both launches used 84 blocks for 64 output tiles. The Stream-K algorithm divides the inner products among blocks, then combines partial sums. Changing which tile contains a token can change where its sums are split and rounded.
2. **Check the prediction.** The column tile indices differed at positions 977–992, 1089–1120 and 1201–1248, counting from zero. Exactly those 96 rows differed at the projection output. Forcing width 128 on both made all 448 common output rows match. At width 112 the grids differed and all 448 rows differed. [Launch traces and tensor comparisons](flip-mmq.md)
3. **Test causation with the stock schedule fixed.** Replacing just those 96 projected rows with the extra run's values moved the gap from −1.597 to +1.493 and changed the first token to `1`. Separately, keeping width 128 and changing the grid from 84 to 64 blocks for both 512-column calls at this projection produced the full answer `100`. [Window swaps](flip-windows.md) · [Layer swaps](flip-swaps.md)
4. **Check whether that path is necessary.** Extra still answered `100` when the common projection outputs matched. Transferring the later 64 rows alone also flipped stock's first digit. [Fusion controls](flip-fusion.md) found several other ways to change the decision. The evidence identifies a sufficient numerical path. It leaves room for others.

### How small a change is enough?

A [binary search](flip-bisect.md) compared two **stock-schedule** captures with different CUDA reduction grids. At position 13, channel 7, changing one projected value from 1.35324788 to 1.35324812 changed the first digit. The original stock and extra runs agree at that position. This is a separate sensitivity test.

An [independent server patch](flip-scalar.md) wrote only those four bytes and let generation finish. Writing the same value back preserved `59`. Even one representable float32 step up or down yielded `100`. Two steps down yielded `59` again. The selected coordinate demonstrates sensitivity and offers no reason to edit activations in production.

The [layer traces](flip-layers.md) and [single-value traces](flip-edge.md) show differences spreading across tokens. In the two-step experiment, the first inferred change in top-eight expert membership occurred at layer 2, at 20 positions. Swapping just two router scores at a single position flipped the original digit in 16 of 20 tests. Reversing all 20 swaps together on the perturbed run still yielded `1`. These [router interventions](flip-router.md) measure sensitivity to scores. Actual expert dispatch was not recorded.

## Why the number 59?

It is both the function's suffix and its zero-based position. Changing the name, moving the definition or replacing the distractor values separately restored `100` in the [initial controls](flip-inputs.md). The [name and position sweep](flip-identity.md) tests which number the errors follow. Across the seven previously failing schedules, we changed the name 85 ways and moved the definition 85 ways per schedule. Of 1,190 altered requests, 1,179 were correct. **Eight of the 11 misses matched the suffix, none matched the position and three matched neither.** For example, renaming the target to `item_81` at position 59 produced `81` under stock. Moving `item_59` to position 55 produced `59`. The swaps also change one other definition and the same file is reused throughout.

There is a useful independent clue. On fresh shuffled file `35-6`, stock answered `91` for `item_91` at position **55**, whose body returned `100`. This error follows the suffix. It cannot tell us whether the original model copied the identifier or arrived at the same number another way.

## Does the fix transfer?

The [standalone patch](../patches/mmq-no-split-k.patch) exposes the existing one-block-per-tile path for applicable NVIDIA Stream-K quantized matrix multiplies. It contains no prompt, model or answer checks. Set `GGML_CUDA_MMQ_NO_SPLIT_K=1` before starting the patched process. Unset or zero keeps the default. [Selected CUDA backend tests](../results/flip/flag/backend-tests.txt) passed in both modes. The [off/on reversal](../results/flip/flag/rows.jsonl) reproduced both answers on the same build.

The configuration-only alternative keeps Q8_0 keys and sets `--cache-type-v f16`. At context 4,096 it added 18.75 MiB to the reported main CUDA KV buffer. Both it and stock scored 256/256 in the [first validation study](flip-validation.md).

The [second study](flip-generalize.md) completed all 64 planned blocks and retained all 6,656 requests. Each policy saw the same 1,024 new lookups, 64 replays and 192 library tasks with three requests per task. Timing differences are paired medians over new lookups.

| Policy | Original correct | New correct | Gains / losses vs stock | Added time |
|---|---:|---:|---:|---:|
| Stock | 0/64 | 1,023/1,024 | — | — |
| Whole tiles | 64/64 | 1,019/1,024 | 0 / 4 | 33.3 ms |
| F16 values | 64/64 | 1,022/1,024 | 0 / 1 | 1.1 ms |
| Both | 64/64 | 1,022/1,024 | 1 / 2 | 37.9 ms |

![Schedule sensitivity of item_59. Stock and whole tiles each missed seven schedules, F16 values missed two, and both missed one.](flip-schedules.svg)

The [45-schedule stress test](flip-stress.md) asks a different question about robustness to batching on four selected prompts. On the original prompt, stock and whole tiles each scored 38/45. Whole tiles gained six correct schedules and lost six others. F16 values scored 43/45 and the combination scored 44/45. We also [repeated the grid with both keys and values in F16](flip-kv16.md), which also scored 44/45 on this prompt.

For the harder CPython tasks, stock and whole tiles each got just 32/192 cached follow-ups right. The high lookup scores do not carry over to general code reasoning. These small error counts, synthetic inputs and single hardware setup give no basis for a universal accuracy or speed claim.
