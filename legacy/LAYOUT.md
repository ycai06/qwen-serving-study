# Prompt layout experiment

Both arms enable caching and send identical information. The original puts a changing request ID first. The patch moves that ID after the stable source. Each measurement follows a fresh prime.

|Functions|Pairs|Original / patched median seconds|Original / patched exact|Original / patched median reused tokens|
|---|---:|---|---|---|
|48|210|1.315 / 0.792|210 / 207|13.0 / 170.0|
|96|222|1.994 / 0.789|220 / 219|13.0 / 842.0|
|192|215|3.680 / 0.759|211 / 212|13 / 2278|
