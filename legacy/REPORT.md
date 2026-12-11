# Qwen coding follow-up latency

The client patch puts changing request metadata after the repeated source file. Both arms use the same model, chat template, temperature, questions, IDs, and enabled prompt caching. Each timed follow-up has an untimed preceding request. Arm order is randomized. Results measure local follow-up wall time.

|Segment|Functions|Pairs|Original / patched median seconds|Original / patched exact|Correct → wrong / wrong → correct|
|---|---:|---:|---|---|---|
|All|48|210|1.315 / 0.792|210 / 207|3 / 0|
|All|96|222|1.994 / 0.789|220 / 219|3 / 2|
|All|192|215|3.680 / 0.759|211 / 212|2 / 3|
|Original router|48|100|1.270 / 0.774|100 / 99|1 / 0|
|Original router|96|128|1.944 / 0.771|127 / 126|2 / 1|
|Original router|192|85|3.524 / 0.730|83 / 83|1 / 1|
|Temporary router|48|110|1.349 / 0.819|110 / 108|2 / 0|
|Temporary router|96|94|2.053 / 0.805|93 / 93|1 / 1|
|Temporary router|192|130|3.757 / 0.772|128 / 129|1 / 2|

The source family and questions repeat across trials, so the number of timed pairs measures timing repeatability. It overstates independent evidence about coding accuracy. Reordering metadata changes the input token sequence. This design cannot attribute individual answer changes solely to cache arithmetic. The fixed-ID pilot is excluded. The benchmark uses a synthetic request ID, and no production application was patched.

See the [current offline analysis](../docs/layout-results.md) for the separate restart segments and the [reproduction commands](README.md) for the archived schedule.
