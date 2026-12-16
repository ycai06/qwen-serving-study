"""Verify the single-prompt CUDA dispatch probe and render its paired results."""

import argparse
import json
import math
import re
from pathlib import Path

from checkpoint_bench import FLAGS, ROOT
from flip_bench import fingerprint
from flip_inputs import examples
from report import require

ARCHIVE = ROOT / "results/flip/fusion"
REPORT = ROOT / "docs/flip-fusion.md"
BATCHES = {"stock": [13, 852, 512, 4], "extra": [13, 852, 448, 64, 4]}
BINARIES = (
    "llama-server",
    "libllama-server-impl.so",
    "libllama.so",
    "libggml-cpu.so",
    "libggml-cuda.so",
)


def validate_config(config):
    require(
        config["experiment"] == "fusion" and config["flags"] == FLAGS,
        "Unexpected fusion configuration",
    )
    require(
        config["weights"]
        == json.loads((ROOT / "results/checkpoints/weights.json").read_text()),
        "Weight manifest differs",
    )
    require(isinstance(config["gpu"], str) and config["gpu"].strip(), "Missing GPU")
    require(
        all(
            re.fullmatch("[a-f0-9]{64}", config["hashes"].get(name, ""))
            for name in BINARIES
        ),
        "Incomplete build fingerprints",
    )


def validate_counters(counters, op):
    """Each process emits only entries with nonzero skips or successful matches."""
    require(isinstance(counters, dict) and counters, "Missing dispatch counters")
    for name, counts in counters.items():
        require(
            re.fullmatch("[A-Z][A-Z0-9_]*", name) and name != "ALL",
            "Unknown counter name",
        )
        require(
            isinstance(counts, list)
            and len(counts) == 2
            and all(type(n) is int and n >= 0 for n in counts),
            "Bad dispatch counter",
        )
        skipped, fused = counts
        if op == "ALL" or name == op:
            require(skipped > 0 and fused == 0, "Target dispatch was not bypassed")
        else:
            require(skipped == 0 and fused > 0, "Unexpected dispatch bypass")
    if op not in ("ALL", "baseline"):
        require(
            op in counters and len(counters) > 1, "Missing selective dispatch evidence"
        )


def validate_row(row, op, policy, repeat, prompt_hash):
    require(
        row["policy"] == policy
        and row["skipped"] == op
        and type(row["repeat"]) is int
        and row["repeat"] == repeat,
        "Unexpected dispatch schedule",
    )
    require(row["id"] == "original" and row["sha256"] == prompt_hash, "Wrong prompt")
    require(
        row["prompt_n"] == 1381
        and type(row["cache_n"]) is int
        and row["cache_n"] == 0
        and row["created"] == row["restored"] == [],
        "Unexpected length, checkpoint write or reuse",
    )
    require(
        row["top"] == []
        and row["finish"] == "stop"
        and math.isfinite(row["seconds"])
        and row["seconds"] > 0,
        "Unexpected scoring, stop or timing",
    )
    answer = row["answer"]
    require(
        isinstance(answer, str) and re.fullmatch(r"[15][0-9]*", answer),
        "Unexpected first digit or answer format",
    )
    require(
        row["batches"] == BATCHES[policy] + [1] * len(answer)
        and all(type(n) is int for n in row["batches"]),
        "Wrong prefill or generation schedule",
    )
    raw = row["raw"]
    require(
        isinstance(raw, list)
        and len(raw) == 2
        and all(type(x) in (float, int) and math.isfinite(x) for x in raw),
        "Bad first-token logits",
    )
    require(
        raw[0] != raw[1] and (raw[0] > raw[1]) == (answer[0] == "1"),
        "Logits disagree with greedy first digit",
    )
    validate_counters(row["counters"], op)


def validate_rows(rows):
    """Recreate the collector's stock-first union of observed baseline start ops."""
    case = examples()[0]
    require(
        case["id"] == "original" and case["expected"] == "100", "Changed reference case"
    )
    sha = fingerprint(case["prompt"])
    groups = {}
    ops = ["baseline", "ALL"]
    stream = iter(rows)
    for op in ops:
        for policy in BATCHES:
            first = None
            for repeat in range(2):
                row = next(stream, None)
                require(row is not None, "Missing dispatch request")
                validate_row(row, op, policy, repeat, sha)
                if first is None:
                    first = row
                else:
                    require(
                        first["counters"] == row["counters"],
                        "Process counters disagree",
                    )
                    require(
                        first["answer"] == row["answer"] and first["raw"] == row["raw"],
                        "Repeated answer or logits differ",
                    )
            groups[op, policy] = first
            if op == "baseline":
                ops.extend(
                    name for name in sorted(first["counters"]) if name not in ops
                )
            if op == "ALL":
                require(
                    groups["baseline", policy]["counters"].keys()
                    <= first["counters"].keys(),
                    "ALL omits a baseline operation",
                )
    require(next(stream, None) is None, "Unexpected trailing requests")
    return ops, groups


def summarize(path):
    validate_config(json.loads((path / "config.json").read_text()))
    with (path / "rows.jsonl").open() as stream:
        ops, groups = validate_rows(map(json.loads, stream))
    changed = [f"`{op}`" for op in ops[2:] if groups[op, "stock"]["answer"] == "100"]
    extra_correct = sum(groups[op, "extra"]["answer"] == "100" for op in ops)
    lines = [
        "# Can CUDA dispatch choices change the first digit?",
        "",
        (
            f"Stock answered `{groups['baseline', 'stock']['answer']}` with normal dispatch. "
            f"Skipping all fusion attempts changed its answer to `{groups['ALL', 'stock']['answer']}`. "
            f"Skipping one starting operation at a time also produced the correct answer, `100`, "
            f"for {', '.join(changed)}. The extra split gave `100` in {extra_correct} of {len(ops)} conditions."
        ),
        "",
        (
            f"These are {len(groups) * 2} requests for **one selected prompt**. A new process ran a warm-up "
            "and two greedy requests for each condition and schedule. Both requests agreed on the answer "
            "and both logged scores in every process. The responses had zero cached tokens, no checkpoint "
            "writes or restores and 1,381 input tokens. Stock used batches of 13, 852, 512 and 4. "
            "Extra divided the 512-token batch into 448 and 64."
        ),
        "",
        "## First-token decisions",
        "",
        (
            "The gap is the raw logit for digit 1 minus the logit for digit 5 before sampling. "
            "Positive values favor the first digit of 100. These two logits alone do not describe the whole vocabulary."
        ),
        "",
        "| Bypassed start operation | Stock answer | Stock gap | Extra answer | Extra gap |",
        "|---|---:|---:|---:|---:|",
    ]
    for op in ops:
        cells = [f"`{op}`"]
        for p in BATCHES:
            row = groups[op, p]
            one, five = row["raw"]
            cells.extend([row["answer"], f"{one - five:+.5f}"])
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## What the counters measure",
            "",
            (
                "Skipped counts host decisions where the probe bypassed a fusion attempt. Some would have "
                "failed to match even with normal dispatch. Fused counts successful matches across all start "
                "operations. Each row counts a process once, including warm-up and graph capture. Replaying "
                "a captured CUDA graph does not rerun the host matching logic. These counts cannot measure "
                "kernel launches or per-request work."
            ),
            "",
            "| Bypassed start operation | Stock skipped | Stock fused | Extra skipped | Extra fused |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for op in ops:
        cells = [f"`{op}`"]
        for p in BATCHES:
            counters = groups[op, p]["counters"]
            cells.extend(
                f"{sum(column):,}" for column in zip(*counters.values(), strict=True)
            )
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            (
                "The probe bypasses the CUDA matcher by the **first operation** of a candidate group. "
                "This can expose other fusion opportunities downstream. It leaves allocation dependencies "
                "and graph-level fused operations in place. The separate [global fusion control](flip-controls.md) "
                "also disables the backend pass that adds allocation dependencies and can reorder nodes."
            ),
            "",
        ]
    )
    base = groups["baseline", "stock"]["counters"]
    if "MUL" in ops:
        bypass = groups["MUL", "stock"]["counters"]
        if "ADD" in bypass and "ADD" not in base:
            lines.extend(
                [
                    (
                        f"For example, stock recorded {base['MUL'][1]:,} successful matches starting with "
                        f"`MUL` at baseline. When `MUL` was skipped, {bypass['ADD'][1]:,} matches starting "
                        "with `ADD` appeared. The counters cover generation as well as prefill, and the "
                        "answers have different lengths."
                    ),
                    "",
                ]
            )
    lines.extend(
        [
            (
                "The result shows sensitivity to dispatch choices on this build. It does not isolate one "
                "kernel, prove a rounding mechanism or establish a general accuracy benefit."
            ),
            "",
            (
                "[Probe patch](../patches/fusion-probe.patch) · [Collector](../flip_fusion.py) · "
                "[Configuration](../results/flip/fusion/config.json) · [Responses and counters](../results/flip/fusion/rows.jsonl)"
            ),
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rendered = summarize(args.input)
    if args.check:
        require(rendered == REPORT.read_text(), "Fusion report is stale")
    elif args.input == ARCHIVE:
        REPORT.write_text(rendered)
    else:
        print(rendered, end="")
