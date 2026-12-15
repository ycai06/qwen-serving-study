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
