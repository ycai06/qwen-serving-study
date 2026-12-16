"""Exploratory repetition of the stress test with F16 keys and values."""

import argparse
import json
from pathlib import Path

from flip_stress import cases, collect
from flip_stress_report import ARCHIVE, load, load_config, metrics, validate
from report import require

DATA = ARCHIVE.parent / "stress-kv16"
REPORT = DATA.parents[2] / "docs/flip-kv16.md"


def summarize(path):
    config = load_config(path, "stress-kv16")
    if path == DATA:
        require(
            config["hashes"] == load_config(ARCHIVE, "stress")["hashes"],
            "Build changed",
        )
    with (path / "rows.jsonl").open() as stream:
        data = validate(map(json.loads, stream), kv16=True)
    data.update(load(ARCHIVE))
    lines = [
        "# Does increasing both key and value precision eliminate failures?",
        "",
        "After seeing the [stress test](flip-stress.md), we repeated its 45 schedules with F16 keys and values and default CUDA reductions. Each of the four selected prompts has the answer 100. Gains and losses compare with the published stock answers on the same schedules. Changed counts answers differing from the F16 unsplit reference for that prompt. These runs happened later and are excluded from timing comparisons.",
        "",
        "| Prompt | Exact | Gains | Losses | Changed |",
        "|---|---:|---:|---:|---:|",
    ]
    for case in cases():
        key = case["id"]
        hits, gains, losses, flips, _ = metrics(data, [key], "kv16")
        lines.append(f"| {key} | {hits}/45 | {gains} | {losses} | {flips}/44 |")
    return "\n".join(
        [
            *lines,
            "",
            "[Rows](../results/flip/stress-kv16/rows.jsonl) · [Earlier precision test](flip-validation.md)",
            "",
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--input", type=Path, default=DATA)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.output:
        require(args.model, "Supply --model")
        collect(args, kv16=True)
    elif args.check:
        require(summarize(args.input) == REPORT.read_text(), "Stale F16 results")
    elif args.input == DATA:
        REPORT.write_text(summarize(DATA))
    else:
        print(summarize(args.input), end="")
