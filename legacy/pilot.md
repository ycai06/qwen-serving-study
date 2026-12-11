# Faster follow-up questions on Qwen4-35B-A3B

When a coding assistant asks several questions about the same file, can the server reuse work from reading that file? This experiment measures llama.cpp prompt caching on a quantized Qwen4-35B-A3B running on an RTX 5080 with CPU offload available.

The synthetic module has 96 functions with known integer return values. Each request includes the source followed by a question. The grader compares the entire stripped response with the expected integer. A blank response fails. The completion API uses greedy decoding and stops at a newline.

Follow the [legacy rerun instructions](README.md) for the seven-request and paired pilots. Each run uses a fresh output directory. The paired pilot primes the server with the same reference question before every timed request. It alternates cache order and measures both modes on each of six questions. Read `measurement.seconds` as client wall time, `prompt_ms` as server prompt processing time, `predicted_ms` as generation time, and `cache_n` as reused prompt tokens. Both calls are recorded. Priming time is excluded from follow-up latency.

This measures warm follow-up questions on a shared source file. Independent conversations, long generated answers and real coding tasks require separate experiments. Laptop-to-cloud network latency and cloud throughput are unmeasured.

## Local results

Median latency fell from 1.659 s to 0.681 s. Exact answers fell from 4/6 to 2/6. The six paired trials do not establish the cause of the output differences.

|Function|Cache|Answer|Correct|Seconds|Reused tokens|
|---|---|---|---|---:|---:|
|20|False|'60'|True|1.890|0|
|20|True|'60'|True|0.724|803|
|21|True|'63'|True|0.721|803|
|21|False|'63'|True|1.690|0|
|22|False|'66'|True|1.651|0|
|22|True|'{}'|False|0.678|803|
|23|True|''|False|0.646|803|
|23|False|''|False|1.635|0|
|24|False|'72'|True|1.668|0|
|24|True|''|False|0.632|803|
|25|True|'{}'|False|0.684|803|
|25|False|'{}'|False|1.639|0|
