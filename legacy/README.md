# Earlier Qwen experiments

These trials on a local RTX 5080 led to the [647-pair layout study](../docs/layout-results.md). All questions use generated Python functions whose names predict their answers. They measure repeated-request timing under a controlled workload. They provide little evidence about real coding accuracy.

| Stage | Saved data | What changed |
|---|---|---|
| Initial raw completions | [7 requests](runs.jsonl) | Newline stopping produced occasional empty answers. |
| Paired raw pilot | [12 measurements](paired.jsonl) · [results](pilot.md) | Six questions, two cache settings and a fresh prime before each timed request. |
| Repeatability | [48 blocks](reliability.jsonl) · [protocol](RESEARCH.md) · [results](RELIABILITY.md) · [summary](FINDINGS.md) | Repeated each cache setting twice and compared raw and chat requests. The archive contains the first 48 of 276 scheduled blocks. |
| Fixed-ID layout pilot | [32 pairs](layout-pilot.jsonl) · [results](layout-pilot.md) | Reusing the same two IDs allowed older cached requests to affect both arms. The main study excluded these pairs and generated new IDs per pair. |

The [early layout table](LAYOUT.md) and [early report](REPORT.md) describe the same 647 pairs as the current analysis. The early report combines both temporary server sessions. The current analysis separates them and weights repeated questions explicitly.

## Reproduce from the repository root

Inspect saved data offline with Python 3 and the standard library.

```sh
python3 legacy/analyze.py
python3 analysis.py --check
python3 layout_bench.py --replay-archive --dry-run
```

For live reruns, use an idle llama.cpp server with the model alias `qwen4-35b-a3b`. The scripts default to `http://127.0.0.1:8080` and accept `QWEN_BASE` for a different server. Each command writes to a fresh directory under `runs/`. The reliability runner now takes an explicit block count to reproduce the archived cutoff.

```sh
python3 legacy/benchmark.py
python3 legacy/paired.py
python3 legacy/reliability.py --blocks 48
python3 layout_bench.py --pairs 12
```

For an existing reliability rerun, pass its new JSONL file to `python3 legacy/analyze.py`. The fixed-ID layout pilot is retained as a record of the confound. The main runner's `--replay-archive` option replays the corrected workload in its recorded trial order, including both seed changes. It sends 2,588 requests and leaves server restarts to the operator.
