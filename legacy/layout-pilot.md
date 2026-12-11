# Prompt layout experiment

Both arms enable caching and send identical information. The original puts a changing request ID first. The patch moves that ID after the stable source. Each measurement follows a fresh prime.

|Functions|Pairs|Original / patched median seconds|Original / patched exact|Original / patched median reused tokens|
|---|---:|---|---|---|
|48|10|0.801 / 0.779|10 / 10|157.0 / 156.0|
|96|8|1.298 / 0.759|8 / 8|492.5 / 828.0|
|192|14|0.746 / 0.709|14 / 14|2265.0 / 2264.0|
