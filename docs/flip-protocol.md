# Why did item_59 return 59?

This investigation starts from the selected [file 27 failure](transfer-results.md). On a user request for the value of item_59, the model should emit 100. The published stock policy returned 59 on 28 identical fresh requests. Repetitions are stability checks on one prompt.

## Diagnosis plan

1. Reproduce all four policies with the published build. Compare plain greedy decoding with first-step probability logging. Check token IDs against text and inspect the score difference between the first digits 1 and 5. A decision on the first token precedes the generation of the second and third digits.
2. Cross target name, definition position and literal on two backgrounds. One cell is the original. A name swap also changes another definition to keep names unique. A single correct answer after a perturbation cannot identify the internal copying mechanism.
3. Hold input and model fixed. Suppress writes while keeping the same cuts. Compare stock with an extra cut 68 tokens from the end, keeping the same earlier boundary and the last four tokens. Separately disable checkpointing, which can also change cuts. Check actual decode batch sizes, no restored state and raw pre-sampler scores. Vary only an added boundary in the split sweep. These interventions identify the contribution of the prefill schedule within this build.
4. Investigate sensitivity to K/V precision, attention implementation, GPU fusion and CPU placement. The model has recurrent states as well as attention and sparse experts. Internal attention K/V buffers are used within a single request even when prompt reuse is off. Any assertion about a particular numerical path needs a direct intervention.
5. Use a separate diagnostic callback for layer comparisons. Validate endpoints with and without instrumentation. Treat any differences introduced by instrumentation as a limitation. Do not infer the internal mechanism from output text alone.

## Evaluation boundary

Keep the selected case separate from 256 fresh generated files. Half force the answer to 100. The rest use a different random three-digit value. Balance both groups across order positions. Test candidate fixes on the complete set after specifying the intervention. Report losses and gains against stock separately, including ordinary random prompts. Treat the two strata separately because neither is a representative production sample. The tests use local weights and a single server slot. Timing comparisons during diagnostics are out of scope.

## Repair test specified before fresh-file runs

The initial controls showed that changing only V to F16 recovered 100 on the selected stock failure. Choose this as the primary workaround because it retains the stock schedule and changes only one flag. Compare four options on the original placement build with plain greedy decoding. Use Q8_0 for both K and V under stock and extra, Q8_0 keys with F16 values under v16, and F16 for both under kv16. The final two retain the original checkpoint schedule.

For each block, shuffle eight new prompts together with the original and use the same order for each variant. Each group of four blocks balances all policy positions and adjacent predecessors. Warm up once on a short number question in a new server for each block and policy. Compare file-level exact answers, gains, losses and paired latency changes excluding the original. Report the original as a repeated positive control. Record the main CUDA KV allocation from the first startup log entry. That excludes other buffers and does not measure peak usage. This is a local experiment on synthetic short answers. Regressions or inconclusive accuracy evidence preclude a general recommendation to switch precision.

## Independent CUDA patch test

After diagnosing the reduction grid and looking at the first validation set, test a second fix on new data. Apply only [the minimal patch](../patches/mmq-no-split-k.patch) to the pinned upstream tree. The opt-in flag selects one CUDA block per tile for NVIDIA quantized matrix multiplies on the Stream-K path. Default behavior remains available in the same binary. This changes the within-tile accumulation schedule and avoids the separate cross-block reduction. It does not eliminate all shape-dependent arithmetic.

Test the flag on and off with the default Q8_0 buffers and with only the value buffer switched to F16. Keep stock checkpointing enabled. Each process gets a warm-up, 16 fresh files, the original failure, and three CPython pairs with uncached controls. Shuffle the 17 lookup prompts together. Use four ordered blocks per cycle with the earlier balanced policy order. Each new block has four files per stratum, crossing a forced 100 or another random value with ordered or shuffled names. The target always has a two-digit suffix and a position from 10 to 95. Shuffled names ensure the suffix differs from the zero-based position. Analyze file accuracy, paired losses and gains and full-answer latency within this experiment. Report the original separately.

For the library cases, regenerate the three CPython tasks starting at block 10,000. Use the same integer grammar. Counterbalance whether the uncached control precedes the pair or follows it. Compare cached and uncached accuracy and output differences within each policy. The source excerpts repeat. These comparisons broaden the regression check but cannot establish general model quality.

Target 64 blocks. Stop before 01:18 UTC on December 16 if still running and retain only full four-block cycles. Do not select trials by answer or latency. Treat this as a follow-up study since the selected prompt influenced both interventions. The first 256-file study and this test have different inputs and builds.

## Schedule stress test

Replay all 44 additional boundaries from the first controls and the unchanged schedule. Keep the stock checkpoint positions as batch boundaries while suppressing writes. Use the MMQ diagnostic build for its split control and compare default arithmetic, one block per tile throughout the affected MMQ path, F16 values and both. Each schedule runs the four policies in rotating balanced order. Each process handles the original, heldout-011 and heldout-212 from the first validation study, then the rename-only control. All four questions are fresh. Count exact answers and paired gains and losses against default arithmetic within a schedule. These files were deliberately selected to expose sensitivity. Schedules are correlated interventions on the same inputs.

## Separating the two meanings of 59

Select the seven schedules that returned 59 in the boundary controls, including stock. In each, test the original and every possible swap of name or position with another two-digit identifier (85 each). Shuffle the 171 questions per schedule with seed 930180 plus the offset, using zero for stock. Report exact matches and classify all errors by whether the response equals the target name suffix, its zero-based position, both or neither. The correct value remains 100. Reuse and writes stay off.
