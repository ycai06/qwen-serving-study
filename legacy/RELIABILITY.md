# Cache reliability experiment

Complete four-request blocks only. Each cache condition has its own identical uncached prime. Each block tests both conditions twice. Latency excludes priming.

|Format|Functions|Blocks|Off/on exact|Off/on median seconds|Within-off disagreements|Within-on disagreements|Between-condition disagreements (first repeat)|
|---|---:|---:|---|---|---:|---:|---:|
|chat|48|6|12/12 of 12 each|[1.398, 0.839]|0|0|0|
|chat|96|10|20/20 of 20 each|[2.084, 0.801]|0|0|0|
|chat|192|9|18/18 of 18 each|[3.805, 0.759]|0|0|0|
|raw|48|7|2/2 of 14 each|[1.463, 1.031]|0|0|5|
|raw|96|8|0/0 of 16 each|[2.015, 0.985]|0|0|7|
|raw|192|8|0/2 of 16 each|[3.283, 0.94]|0|0|7|
