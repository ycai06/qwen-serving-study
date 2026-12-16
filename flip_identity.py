"""Separate the name suffix from the definition index on failure schedules."""

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

from checkpoint_bench import ROOT
from flip_bench import BINARY, fingerprint, launch, prepare, run, write
from flip_inputs import examples
from report import require

OFFSETS = (0, 6, 7, 12, 64, 96, 112)
ARCHIVE = ROOT / "results/flip/identity"
REPORT = ROOT / "docs/flip-identity.md"


def variants():
    original = examples()[0]
    yield original | {"group": "original", "position": 59}
    lines = original["prompt"].splitlines()
    for i in range(10, 96):
        if i == 59:
            continue
        for group in ("name", "position"):
            copy = lines.copy()
            a, b = 1 + 2 * 59, 1 + 2 * i
            copy[a], copy[b] = copy[b], copy[a]
            if group == "position":
                copy[a + 1], copy[b + 1] = copy[b + 1], copy[a + 1]
            else:
                copy[-1] = copy[-1].replace("item_59", f"item_{i}")
            yield {
                "id": f"{group}-{i}",
                "prompt": "\n".join(copy),
                "group": group,
                "position": i if group == "position" else 59,
                "target": str(i if group == "name" else 59),
                "expected": "100",
            }


def schedule(offset):
    items = list(variants())
    random.Random(930180 + offset).shuffle(items)
    return items


def collect(args):
    prepare(args.output, BINARY, args.model, "identity")
    with (args.output / "rows.jsonl").open("x") as out:
        for offset in OFFSETS:
            env = {"FLIP_NO_WRITE": 1}
            if offset:
                env["FLIP_SPLIT"] = offset
            log = args.output / f"{offset}.log"
            with launch(BINARY, args.model, "stock", log, env=env) as base:
                for case in schedule(offset):
                    result = run(base, case["prompt"], log, scores=False)
                    write(out, case, result, offset=offset)


def summarize(path):
    config = json.loads((path / "config.json").read_text())
    ref = json.loads((ROOT / "results/flip/controls/config.json").read_text())
    require(
        config["experiment"] == "identity"
        and config["weights"] == ref["weights"]
        and config["flags"] == ref["flags"],
        "Different configuration",
    )
    if path == ARCHIVE:
        require(config["hashes"] == ref["hashes"], "Different diagnostic build")
    rows = [json.loads(line) for line in (path / "rows.jsonl").read_text().splitlines()]
    counts = Counter()
    wrong = []
    order = ((offset, item) for offset in OFFSETS for item in schedule(offset))
    for (offset, item), r in zip(order, rows, strict=True):
        batches = [13, 852] + ([516 - offset, offset - 4] if offset else [512]) + [4]
        require(
            r["offset"] == offset
            and r["id"] == item["id"]
            and r["sha256"] == fingerprint(item["prompt"]),
            "Wrong prompt or order",
        )
        require(
            r["cache_n"] == 0
            and r["prompt_n"] == 1381
            and not r["created"]
            and not r["restored"]
            and r["finish"] == "stop"
            and not r["top"],
            "Unexpected inference",
        )
        require(
            r["batches"][: len(batches)] == batches
            and all(x == 1 for x in r["batches"][len(batches) :]),
            "Wrong boundary",
        )
        require(
            len(r["raw"]) == 2 and all(map(math.isfinite, r["raw"])), "Missing logits"
        )
        group = item["group"]
        answer = r["answer"].strip()
        label = (
            "correct"
            if answer == "100"
            else "both"
            if answer == "59" and group == "original"
            else "suffix"
            if answer == item["target"]
            else "index"
            if answer == str(item["position"])
            else "other"
        )
        counts[group, label] += 1
        if label != "correct":
            wrong.append(
                f"| {offset or 'stock'} | {item['target']} | {item['position']} | `{answer}` | {label} |"
            )
    lines = [
        "# Does the wrong answer follow the name or the position?",
        "",
        "The original has the same number in its identifier and its zero-based position. We selected all seven schedules that previously returned 59. For each one, we swapped the target name with another two-digit name and updated the question, leaving values in place. Separately we moved the complete definition by exchanging it with another, leaving the question unchanged. Each sweep covers every other two-digit identifier from 10 through 95.",
        "",
        "The expected answer is always 100. All requests process 1,381 tokens with checkpoint writes and reuse disabled. Rows are repeated interventions on one selected file. A matching number describes the text and cannot establish an internal copying mechanism.",
        "",
        "| Change | Correct | Suffix only | Index only | Both | Other |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group in ("original", "name", "position"):
        lines.append(
            "| "
            + group
            + " | "
            + " | ".join(
                str(counts[group, k])
                for k in ("correct", "suffix", "index", "both", "other")
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Every miss",
            "",
            "Offsets count tokens from the end. Stock has no added split.",
            "",
            "| Offset | Name suffix | Index | Answer | Matches |",
            "|---|---:|---:|---|---|",
            *wrong,
            "",
            "[Runner](../flip_identity.py) · [Rows](../results/flip/identity/rows.jsonl)",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.output:
        require(args.model, "Supply --model")
        collect(args)
    elif args.check:
        require(summarize(args.input) == REPORT.read_text(), "Identity report changed")
    elif args.input == ARCHIVE:
        REPORT.write_text(summarize(args.input))
    else:
        print(summarize(args.input), end="")
