# Why a small edit can cost hundreds of tokens

Imagine asking two questions about the same Python file. A client adds a different request ID each time. Does it matter where that ID goes?

| Layout | Order inside the user message |
|---|---|
| ID first | Request ID → instruction → source → question |
| Source first | Instruction → source → request ID → question |

Both layouts send the same information. A **token** is a unit of model input, often a word fragment. A causal model processes each token in the context of the tokens before it. Change an early ID and even identical code later in the message can have different internal representations. A server can safely reuse a matching beginning, or *prefix*, when it has retained the corresponding state.

## Follow one pair

In the first recorded pair, both layouts asked about function 32 in a 48-function module. Each layout received its own untimed request about function 1 first. Then the ID and question changed, with caching enabled for both follow-ups.

| First pair | ID first | Source first |
|---|---:|---:|
| Tokens reused (`cache_n`) | 13 | 171 |
| Tokens processed (`prompt_n`) | 674 | 516 |
| Total input tokens | 687 | 687 |
| Full response time | 1.276 s | 0.757 s |
| Returned answer | 96 | 96 |

The client sent the same number of tokens in both requests. The server processed 158 fewer in the second layout. Randomizing which layout ran first across pairs reduces the chance that a fixed order explains the difference.

## Find where the time went

**Prefill** processes the uncached input and produces scores for the first output token. **Decode** then generates subsequent tokens, each conditioned on the preceding output. The server reports timing for these stages. A separate client clock covers the entire follow-up through the completed response, including local request handling.

For the 215 pairs with 192 functions, median prompt processing fell from 3,599 to 697 milliseconds. Median generation time stayed near 51–52 milliseconds. Full response time fell from 3.680 to 0.759 seconds, about a 79% reduction. These are separate medians, so adding the stage medians need not reproduce the median client time.

The improvement came from skipping input work. For a long generated answer, decode could account for much more of the wait. This experiment used short integer answers and excluded the first request.

## Investigate the 517-token pattern

After moving the ID, the median number of input tokens processed was **517 at all three file lengths**. That count includes the new suffix as well as any unchanged tokens the server had to process again.

Qwen4 combines Gated DeltaNet layers, which carry a running state, with sparse attention layers. Recovering an earlier running state can require a saved snapshot called a **context checkpoint**. If the prompt changes before a snapshot, that snapshot can contain information from the old text. The server can fall back to an earlier valid snapshot and process the rest again. [Qwen4 architecture](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview) · [Checkpoint restoration in llama.cpp b12977](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/server/server-context.cpp#L4246-L4286)

The benchmark configured a microbatch of 512 tokens, the maximum chunk size for a physical batch. When checkpointing applies, this server version schedules potential boundaries 4 and 4 + 512 tokens before the end of the earlier prompt. Other conditions govern whether a snapshot is saved. [Boundary calculation and save conditions](https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/tools/server/server-context.cpp#L4488-L4570)

Suppose the previous prompt had 1,000 tokens and the new one has 1,001. If the edit invalidates the snapshot at token 996 and the server restores the one at 484, it must process 1,001 − 484 = **517** tokens. This example explains how the count could arise. The original measurements recorded counts, not which snapshot was restored. To test the mechanism, change the microbatch size while keeping the requests fixed, then compare the restored position with the first changed token. Smaller chunks can also make the initial request slower.

## Three questions to be ready for

**Did it preserve answer quality?** The original layout got 641 of 647 exact answers and the revised one got 638. Eight correct answers became incorrect and five went the other way. Reordering the text changes the input itself. These trials cannot isolate cache arithmetic as the cause of an answer change.

**How many independent tasks were there?** The 647 pairs covered 46 question indices and 136 combinations of file size and index. Every answer was three times the index. A model could exploit that pattern without looking up the requested function. Randomize return values and query different positions to make retrieval necessary.

**How would you catch stale answers?** Give a function one random return value, then edit only that value and repeat the question. Check against the new value and an uncached run of the edited input. Count how often the old answer reappears. Test edits near the beginning, middle and end, since each leaves a different amount of reusable context.
