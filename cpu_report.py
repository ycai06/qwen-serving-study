"""Validate CPU crossover runs and compute estimates at the file level."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import median

from cpu_sessions import CPU_FLAGS, MODES, POLICIES, ROOT, SIZES, cases, digest, prompts
from report import require
from reverse_probe import reverse_inputs

ARCHIVE = ROOT / "results/cpu"
REPORT = ROOT / "docs/cpu-results.md"


def validate(row, inputs=None):
    block, size, mode = row["block"], row["size"], row["mode"]
    require(len(row["turns"]) == 7, "Incomplete session")
    available = set()
    for i, (turn, (prompt, expected, edit)) in enumerate(
        zip(
            row["turns"],
            inputs if inputs is not None else prompts(block, size, mode),
            strict=True,
        )
    ):
        require(
            turn["sha256"] == hashlib.sha256(prompt.encode()).hexdigest(),
            "Prompt drift",
        )
        require(turn["expected"] == expected and turn["edit"] is edit, "Wrong label")
        require(math.isfinite(turn["seconds"]) and turn["seconds"] > 0, "Invalid time")
        t, trace = turn["timings"], turn["trace"]
        cached, processed = t["cache_n"], t["prompt_n"]
        total = cached + processed
        require(total == size * 14 + 37 and processed > 0, "Unexpected prompt length")
        require(0 <= cached <= trace["shared"] <= total, "Invalid prefix")
        if i == 0:
            require(not cached and not trace["restored"], "Prime reused state")
        else:
            require(
                trace["restored"] == [cached] and cached in available, "Invalid restore"
            )
            available = {n for n in available if n <= cached}
        for n, mib in trace["created"]:
            require(0 < n <= total and math.isfinite(mib) and mib > 0, "Bad checkpoint")
            available.add(n)


def load(path, *, flags=CPU_FLAGS):
    config = json.loads((path / "config.json").read_text())
    require(config["flags"] == flags, "Server flags changed")
    require(
        config["weights"]
        == json.loads((ROOT / "results/checkpoints/weights.json").read_text()),
        "Unexpected model",
    )
    require(
        config["patch_sha256"] == digest(ROOT / "patches/short-tail.patch"),
        "Patch changed",
    )
    rows = [
        json.loads(line) for line in (path / "sessions.jsonl").read_text().splitlines()
    ]
    sets, remainder = divmod(len(rows), 2 * len(POLICIES) * len(SIZES) * len(MODES))
    require(sets and not remainder, "Expected complete forward and reverse blocks")
    data = {}
    schedule = (
        (block, arm, size, mode)
        for block in range(sets * 2)
        for arm in POLICIES[:: 1 if block % 2 == 0 else -1]
        for size, mode in cases(block)
    )
    for key, row in zip(schedule, rows, strict=True):
        require(
            key == tuple(row[k] for k in ("block", "arm", "size", "mode")),
            "Schedule drift",
        )
        validate(row)
        data[key] = row["turns"]
    return config, sets, data


def paired(stock, extra):
    return list(
        itertools.accumulate(
            a["seconds"] - b["seconds"] for a, b in zip(stock, extra, strict=True)
        )
    )


def sustained(curve):
    return next((i + 1 for i in range(len(curve)) if min(curve[i:]) > 0), None)


def reversal(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    order = [(b, a) for b in range(2) for a in POLICIES[:: 1 if b == 0 else -1]]
    turns = {}
    for row, key in zip(rows, order, strict=True):
        require((row["block"], row["arm"]) == key, "Reversal order changed")
        validate(dict(row, size=48, mode="mixed"), reverse_inputs())
        turns[key] = row["turns"]
    lines = [
        "## What if the late edit comes first?",
        "",
        (
            "A separate post hoc check swapped the two target positions on one fresh "
            "48-function file. This puts the penultimate edit on request 4 and the middle "
            "edit on request 6. Each cell reports stock time minus extra time in seconds "
            "for that request. Two orders on one file are a limited check on turn order. "
            "[Reversal traces](../results/cpu/reverse.jsonl)"
        ),
        "",
        "| Request | Edited function | Stock first (s) | Extra first (s) |",
        "|---:|---|---:|---:|",
    ]
    for i, position in [(3, "Penultimate"), (5, "Middle")]:
        diffs = [
            turns[b, POLICIES[0]][i]["seconds"] - turns[b, POLICIES[1]][i]["seconds"]
            for b in range(2)
        ]
        lines.append(f"| {i + 1} | {position} | {diffs[0]:+.2f} | {diffs[1]:+.2f} |")
    correct = sum(
        t["answer"].strip() == t["expected"]
        for session in turns.values()
        for t in session
    )
    lines.extend(
        [
            "",
            (
                f"Exact answers across both policies and orders were {correct}/28. "
                "These requests are excluded from the main tables."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def summarize(config, sets, data):
    lines = [
        "# Seven requests on the CPU",
        "",
        (
            f"{config['cpu']}, CPU only. {sets} independently generated files per size, "
            f"{len(data)} sessions and {len(data) * 7:,} timed requests. Each file appears in both "
            "usage patterns and both policy orders. [Design](cpu-protocol.md) · "
            "[Configuration](../results/cpu/config.json) · [Sessions](../results/cpu/sessions.jsonl)"
        ),
        "",
        "## Total time saved over seven requests",
        "",
        (
            "For each file, subtract extra-512 time from stock-512 time in each order, then average "
            "the two differences. Positive values favor extra-512. The range shows individual file "
            "estimates. The last columns show medians before averaging orders."
        ),
        "",
        "| Functions | Pattern | Median saved (s) | Range (s) | Extra faster | Stock first (s) | Extra first (s) |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    edit_times = []
    curves = []
    counts = []
    for size, mode in itertools.product(SIZES, MODES):
        runs = [[data[b, arm, size, mode] for arm in POLICIES] for b in range(sets * 2)]
        diffs = [paired(*run) for run in runs]
        files = [
            [(x + y) / 2 for x, y in zip(a, b, strict=True)]
            for a, b in zip(diffs[::2], diffs[1::2], strict=True)
        ]
        if mode == "mixed":
            for i, position in [(3, "Middle"), (5, "Penultimate")]:
                delta = [f[i] - f[i - 1] for f in files]
                edit_times.append(
                    f"| {size} | {position} | {median(delta):+.2f} | "
                    f"{sum(x > 0 for x in delta)}/{sets} |"
                )
        totals = [f[-1] for f in files]
        orders = [median(d[-1] for d in diffs[k::2]) for k in (0, 1)]
        lines.append(
            f"| {size} | {mode} | {median(totals):+.2f} | "
            f"{min(totals):+.2f} to {max(totals):+.2f} | "
            f"{sum(t > 0 for t in totals)}/{sets} | {orders[0]:+.2f} | {orders[1]:+.2f} |"
        )
        cells = [f"{median(col):+.2f}" for col in zip(*files, strict=True)]
        leads = [sustained(f) for f in files]
        distribution = ", ".join(
            f"{i or 'none'} ({leads.count(i)})"
            for i in [*range(1, 8), None]
            if i in leads
        )
        curves.append(
            f"| {size} | {mode} | " + " | ".join(cells) + f" | {distribution} |"
        )
        for k, arm in enumerate(POLICIES):
            sessions = [run[k] for run in runs]
            turns = [t for session in sessions for t in session]
            correct = sum(t["answer"].strip() == t["expected"] for t in turns)
            edits = [(s[i], s[i - 1]) for s in sessions for i in (3, 5) if s[i]["edit"]]
            stale = sum(t["answer"].strip() == prev["expected"] for t, prev in edits)
            old = f"{stale}/{len(edits)}" if edits else "—"
            tokens = [
                median(s[i]["timings"]["prompt_n"] for s in sessions) for i in (1, 3, 5)
            ]
            counts.append(
                f"| {size} | {mode} | {arm} | {tokens[0]:g} | {tokens[1]:g} | "
                f"{tokens[2]:g} | {correct}/{len(turns)} | {old} |"
            )
    lines.extend(
        [
            "",
            "## When did the extra checkpoint stay ahead?",
            "",
            (
                "Median cumulative seconds saved through each request. Request 1 includes the uncached "
                "prompt. The last column lists the first sustained lead by request number, with file "
                "counts in parentheses. A lead must persist through request 7."
            ),
            "",
            "| Functions | Pattern | 1 | 2 | 3 | 4 | 5 | 6 | 7 | Sustained lead |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
            *curves,
            "",
            "## Which edits benefited?",
            "",
            (
                "Exploratory analysis added during collection. Each row isolates the edited "
                "request within mixed sessions. We compute each file’s paired saving for that "
                "request before taking the median. Edit position and turn order vary together."
            ),
            "",
            "| Functions | Edited function | Median saved (s) | Extra faster |",
            "|---:|---|---:|---:|",
            *edit_times,
            "",
            "## Processed input and answer checks",
            "",
            (
                "Median processed tokens at three requests. In mixed sessions request 4 changes a "
                "middle function and request 6 changes the penultimate one. Exact counts include all "
                "requests in both orders. Old answers count edited requests returning the previous "
                "target value. Repeats share labels and do not provide independent accuracy samples."
            ),
            "",
            "| Functions | Pattern | Policy | Request 2 | Request 4 | Request 6 | Exact | Old answers |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
            *counts,
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = summarize(*load(args.input))
    probe = args.input / "reverse.jsonl"
    if args.input == ARCHIVE or probe.exists():
        text += "\n" + reversal(probe)
    if args.check:
        require(text == REPORT.read_text(), "CPU report is stale")
        print("CPU schedules, prompts, traces and results verified.")
    elif args.input == ARCHIVE:
        REPORT.write_text(text)
    else:
        print(text, end="")
