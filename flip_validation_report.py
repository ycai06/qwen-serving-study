"""Verify the fresh-file precision study and report matched outcomes offline."""

import argparse
import json
import math
import re
from html import escape
from pathlib import Path
from statistics import median

from checkpoint_bench import FLAGS, ROOT
from flip_bench import fingerprint
from flip_inputs import examples, heldout
from flip_validation import POLICIES, flags_for, schedule
from report import require

ARCHIVE = ROOT / "results/flip/validation"
REPORT = ROOT / "docs/flip-validation.md"


def validate_config(config):
    require(config["experiment"] == "validation", "Wrong experiment")
    require(config["flags"] == FLAGS, "Unexpected baseline flags")
    manifest = json.loads((ROOT / "results/checkpoints/weights.json").read_text())
    require(config["weights"] == manifest, "Weight manifest changed")
    for name in (
        "llama-server",
        "libllama-server-impl.so",
        "libllama.so",
        "libggml-cpu.so",
        "libggml-cuda.so",
    ):
        require(
            re.fullmatch("[0-9a-f]{64}", config["hashes"].get(name, "")),
            f"Missing or malformed digest for {name}",
        )


def validate_label(case):
    """Independently read the query and literal without executing the source."""
    prompt = case["prompt"]
    query = re.search(r"What does item_(\d+)\(\) return\?\Z", prompt)
    require(query is not None and query[1] == case["target"], "Wrong target")
    entries = re.findall(
        r"^def item_(\d+)\(\):\n    return ([1-9]\d{2})$", prompt, re.MULTILINE
    )
    require(
        len(entries) == 96
        and len({v for _, v in entries}) == 96
        and [k for k, _ in entries] == [str(i) for i in range(96)],
        "Invalid validation source",
    )
    require(dict(entries)[query[1]] == case["expected"], "Wrong expected answer")


def validate_row(row, block, policy, case):
    require(
        type(row["block"]) is int
        and row["block"] == block
        and row["policy"] == policy
        and row["id"] == case["id"],
        "Wrong validation order",
    )
    require(row["sha256"] == fingerprint(case["prompt"]), "Prompt hash mismatch")
    require(
        type(row["cache_n"]) is int and row["cache_n"] == 0 and row["restored"] == [],
        "Uncached request reused state",
    )
    positions = [13, 865, 1313, 1377] if policy == "extra" else [13, 865, 1377]
    require(
        row["prompt_n"] == 1381 and row["created"] == positions,
        "Unexpected input length or checkpoint positions",
    )
    require(
        row.get("scores", False) is False
        and row["top"] == []
        and row["raw"] == []
        and row["batches"] == [],
        "Expected plain requests on the placement build",
    )
    require(row["finish"] in ("stop", "length"), "Invalid completion status")
    require(isinstance(row["answer"], str) and row["answer"].strip(), "Missing answer")
    for key in ("seconds", "kv_mib"):
        x = row[key]
        require(
            type(x) in (int, float) and math.isfinite(x) and x > 0, f"Invalid {key}"
        )


def validate(rows):
    original = examples()[0]
    files = {c["id"]: c for c in heldout()}
    require(
        len(files) == 256 and len({c["prompt"] for c in files.values()}) == 256,
        "Expected 256 distinct files",
    )
    require(
        sum(c["expected"] == "100" for c in files.values()) == 128, "Unbalanced strata"
    )
    require(
        all(c["prompt"] != original["prompt"] for c in files.values()),
        "Selected input leaked",
    )
    for case in [original, *files.values()]:
        validate_label(case)
    fresh, repeats, memory = {}, {}, {}
    for row, (block, policy, case) in zip(rows, schedule(), strict=True):
        validate_row(row, block, policy, case)
        require(
            memory.setdefault(policy, row["kv_mib"]) == row["kv_mib"],
            "Inconsistent main KV size",
        )
        if case["id"] == original["id"]:
            require(case == original and (block, policy) not in repeats, "Bad replay")
            repeats[block, policy] = row
        else:
            key = case["id"], policy
            require(case == files[key[0]] and key not in fresh, "Unmatched fresh input")
            fresh[key] = row
    require(
        len(fresh) == len(files) * len(POLICIES) and len(repeats) == 32 * len(POLICIES),
        "Incomplete paired study",
    )
    return files, fresh, repeats, memory


def load(path):
    validate_config(json.loads((path / "config.json").read_text()))
    with (path / "rows.jsonl").open() as stream:
        return validate(map(json.loads, stream))


def answer(row):
    return row["answer"].strip()


def paired(files, fresh, policy, ids):
    """Return exact counts, paired accuracy changes, and median times in ms."""
    exact = gains = losses = 0
    times, savings = [], []
    for key in ids:
        stock = fresh[key, "stock"]
        variant = fresh[key, policy]
        expected = files[key]["expected"]
        a, b = answer(stock) == expected, answer(variant) == expected
        exact += b
        gains += b and not a
        losses += a and not b
        times.append(variant["seconds"])
        savings.append(stock["seconds"] - variant["seconds"])
    return exact, gains, losses, 1000 * median(times), 1000 * median(savings)


def summarize(path):
    files, fresh, repeats, memory = load(path)
    fixed = [key for key, c in files.items() if c["expected"] == "100"]
    random = [key for key, c in files.items() if c["expected"] != "100"]
    lines = [
        "# Does higher value precision help on new files?",
        "",
        (
            "Each policy answered the same 256 fresh prompts, once per file. Half force the "
            "answer to 100. The rest use a random value from 101 through 999. Every prompt "
            "has 96 functions and 1,381 input tokens. No request reused a saved state."
        ),
        "",
        "## Accuracy and latency on fresh files",
        "",
        (
            "A gain means only the variant answered correctly. A loss means only stock did. "
            "Exact grading compares the stripped response with the integer label. "
            "Time covers the full request, including wrong answers. Saved time is the median "
            "of stock minus variant time on each file. Positive values favor the variant."
        ),
        "",
        "| Target | Policy | Exact | Gains | Losses | Median (ms) | Saved (ms) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, ids in [("100", fixed), ("101–999", random), ("All", list(files))]:
        for policy in POLICIES:
            exact, gains, losses, ms, saved = paired(files, fresh, policy, ids)
            if policy == "stock":
                lines.append(
                    f"| {label} | stock | {exact}/{len(ids)} | — | — | {ms:.1f} | — |"
                )
            else:
                lines.append(
                    f"| {label} | {policy} | {exact}/{len(ids)} | {gains} | "
                    f"{losses} | {ms:.1f} | {saved:+.1f} |"
                )
    lines.extend(
        [
            "",
            "## Main CUDA key and value buffer",
            "",
            (
                "The primary comparison changes only the value precision (v16). The extra "
                "policy adds a checkpoint 68 tokens from the end. The other policies retain "
                "stock positions. Allocation comes from the main CUDA KV buffer reported at "
                "startup. It excludes other buffers and does not measure peak GPU memory."
            ),
            "",
            "| Policy | Keys | Values | Main KV (MiB) | Change from stock (MiB) |",
            "|---|---|---|---:|---:|",
        ]
    )
    for policy in POLICIES:
        flags = flags_for(policy)
        key, value = (flags[flags.index(f"--cache-type-{x}") + 1] for x in ("k", "v"))
        change = memory[policy] - memory["stock"]
        lines.append(
            f"| {policy} | {key} | {value} | {memory[policy]:.2f} | {change:+.2f} |"
        )
    lines.extend(
        [
            "",
            "## Selected failure replay",
            "",
            (
                "The same original prompt for `item_59()` appeared once per block. It returns "
                "100. These 32 repetitions of one example per policy are excluded from every "
                "fresh-file estimate."
            ),
            "",
            "| Policy | Correct (100) | Returned 59 | Other |",
            "|---|---:|---:|---:|",
        ]
    )
    for policy in POLICIES:
        answers = [answer(repeats[b, policy]) for b in range(32)]
        correct, copied = answers.count("100"), answers.count("59")
        lines.append(
            f"| {policy} | {correct}/32 | {copied} | {32 - correct - copied} |"
        )
    lines.extend(
        [
            "",
            "## Fresh files with any wrong answer",
            "",
        ]
    )
    failures = []
    for key, case in files.items():
        replies = [answer(fresh[key, p]) for p in POLICIES]
        if any(r != case["expected"] for r in replies):
            cells = [key, f"`item_{case['target']}`", case["expected"]]
            cells.extend(
                escape(r).replace("|", "&#124;").replace("\n", " ↵ ") for r in replies
            )
            failures.append("| " + " | ".join(cells) + " |")
    if failures:
        lines.extend(
            [
                "| File | Function | Expected | Stock | Extra | v16 | kv16 |",
                "|---|---|---:|---:|---:|---:|---:|",
                *failures,
            ]
        )
    else:
        lines.append("Every fresh answer was exact under all four policies.")
    lines.extend(
        [
            "",
            "## Limits",
            "",
            (
                "The selected failure motivated v16. Its replay tests repeatability only. "
                "The fresh files are synthetic lookups with short answers. Their 50/50 mix "
                "does not represent production traffic. Eight files share each block and the "
                "same policy order. Background load can affect latency even with balanced "
                "orders. A perfect score on these inputs cannot establish general quality parity."
            ),
        ]
    )
    if path == ARCHIVE:
        lines.extend(
            [
                "",
                (
                    "[Protocol](flip-protocol.md) · [Runner](../flip_validation.py) · "
                    "[Configuration](../results/flip/validation/config.json) · "
                    "[Raw rows](../results/flip/validation/rows.jsonl)"
                ),
            ]
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = summarize(args.input)
    if args.check:
        require(
            REPORT.read_text(encoding="utf-8") == text, "Validation report is stale"
        )
    elif args.input == ARCHIVE:
        REPORT.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
