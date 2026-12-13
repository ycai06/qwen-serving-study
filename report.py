"""Validate every arm against the same generated inputs, then summarize the traces."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from workloads import ARMS, schedule, tasks

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "results/checkpoints"
REPORT = ROOT / "docs/checkpoints.md"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(row, case):
    digest = hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()
    require(row["input_sha256"] == digest, f"Prompt drift for {case['id']}")
    for field in ("id", "kind", "expected", "prime_expected"):
        require(row[field] == case[field], f"Invalid {field}")
    require(
        (row["control"] is not None) == (case["kind"] in {"edit", "medium"}),
        "Uncached control missing or unexpected",
    )
    for step in ["prime", "follow", "control"]:
        item = row[step]
        if item is None:
            continue
        t = item["timings"]
        require(math.isfinite(item["seconds"]) and item["seconds"] > 0, "Invalid time")
        require(t["prompt_n"] > 0 and t["predicted_n"] > 0, "Invalid token count")
        trace = item["trace"]
        total = t["cache_n"] + t["prompt_n"]
        require(0 <= t["cache_n"] <= trace["shared"] <= total, "Impossible reuse")
        if step != "follow":
            require(t["cache_n"] == 0 and not trace["restored"], "Uncached request reused state")
        if trace["restored"]:
            require(trace["restored"] == [t["cache_n"]], "Restoration disagrees with counters")
            require(
                t["cache_n"] in [n for n, _ in row["prime"]["trace"]["created"]],
                "Restored position was absent from the prime",
            )
    if row["control"]:
        t = row["follow"]["timings"]
        require(
            row["control"]["timings"]["prompt_n"] == t["cache_n"] + t["prompt_n"],
            "Control and follow-up lengths differ",
        )


def load(path):
    config = json.loads((path / "config.json").read_text())
    require(config["arms"] == {k: list(v) for k, v in ARMS.items()}, "Unexpected policies")
    require(config["schedule"] == [list(pair) for pair in schedule()], "Schedule changed")
    patch = (ROOT / "patches/short-tail.patch").read_bytes()
    require(config["patch_sha256"] == hashlib.sha256(patch).hexdigest(), "Patch changed")
    rows = [json.loads(line) for line in (path / "trials.jsonl").read_text().splitlines()]
    expected = [(b, a, c) for b, a in schedule() for c in tasks(b)]
    require(len(rows) == len(expected), "Incomplete or duplicated run")
    for row, (block, arm, case) in zip(rows, expected, strict=True):
        require((row["block"], row["arm"]) == (block, arm), "Arm order changed")
        validate(row, case)
    return rows


def exact(row, step="follow"):
    key = "prime_expected" if step == "prime" else "expected"
    return row[step]["answer"].strip() == row[key]


def replay(row):
    return row["follow"]["trace"]["shared"] - row["follow"]["timings"]["cache_n"]


def summarize(rows):
    lines = [
        "# Which checkpoint does Qwen restore?",
        "",
        f"{len(rows)} measured two-turn trials. Every configuration uses the same 23 cases, "
        "split between two runs in reverse configuration order. Each trial starts with an uncached prime. "
        "Times below are medians in milliseconds. [Protocol](protocol.md) · [Raw traces](../results/checkpoints/trials.jsonl)",
        "",
        "## Timing and correctness by edit type",
        "",
        "Processed includes new input. Replayed counts only unchanged tokens processed again. "
        "Two-turn time sums both requests within a trial before taking the median. "
        "A win means a shorter follow-up than the matched stock-512 case.",
        "",
    ]
    reference = {r["id"]: r for r in rows if r["arm"] == "stock-512"}
    groups = [
        ("suffix", "New question, unchanged code"),
        ("medium", "New question and an earlier code change"),
        ("edit", "Changed answer, same question"),
        ("cpython", "CPython excerpts"),
    ]
    for kind, title in groups:
        lines.extend(
            [
                f"### {title}",
                "",
                "| Policy | Processed | Replayed | Prime | Follow-up | Two turns | Exact | Wins |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm in ARMS:
            group = [r for r in rows if r["arm"] == arm and r["kind"] == kind]
            n = len(group)
            wins = sum(
                r["follow"]["seconds"] < reference[r["id"]]["follow"]["seconds"] for r in group
            )
            win_text = "—" if arm == "stock-512" else f"{wins}/{n}"
            processed = median(r["follow"]["timings"]["prompt_n"] for r in group)
            repeated = median(replay(r) for r in group)
            first = [r["prime"]["seconds"] * 1000 for r in group]
            second = [r["follow"]["seconds"] * 1000 for r in group]
            total = median(a + b for a, b in zip(first, second, strict=True))
            lines.append(
                f"| {arm} | {processed:g} | {repeated:g} | {median(first):.0f} | "
                f"{median(second):.0f} | {total:.0f} | {sum(map(exact, group))}/{n} | {win_text} |"
            )
        lines.append("")

    lines.extend([
        "## Does the extra checkpoint recover its setup cost?",
        "",
        "Each saving is stock-512 time minus extra-512 time for the same case. "
        "Positive values favor the extra checkpoint. We take the median after subtracting, "
        "so these values can differ from the difference between the medians above. "
        "Wins count strictly faster cases regardless of correctness.",
        "",
        "| Workload | Follow-up saving (ms) | Follow-up wins | Two-turn saving (ms) | Two-turn wins |",
        "|---|---:|---:|---:|---:|",
    ])
    for kind, title in groups:
        group = [r for r in rows if r["arm"] == "extra-512" and r["kind"] == kind]
        cells = [title]
        for steps in [("follow",), ("prime", "follow")]:
            savings = [
                sum(reference[r["id"]][step]["seconds"] - r[step]["seconds"] for step in steps)
                for r in group
            ]
            cells.extend([f"{1000 * median(savings):+.0f}", f"{sum(v > 0 for v in savings)}/{len(group)}"])
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "The CPython timings include truncated answers. For longer sessions on unchanged "
        "files, see the [separate seven-request experiment](diagnostics.md).",
        "",
    ])

    lines.extend(
        [
            "## Inspect a matched trace",
            "",
            "The same question about function 19 appears in every arm. Offsets count tokens from the start of the prime.",
            "",
            "| Policy | Prime tokens | Saved positions | Shared | Restored | Replayed | New suffix |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for arm in ARMS:
        row = next(r for r in rows if r["id"] == "suffix-0-19" and r["arm"] == arm)
        prime = row["prime"]
        f = row["follow"]
        t = f["timings"]
        positions = ", ".join(str(n) for n, _ in prime["trace"]["created"])
        restored = ", ".join(map(str, f["trace"]["restored"])) or "none"
        lines.append(
            f"| {arm} | {prime['timings']['prompt_n']} | {positions} | {f['trace']['shared']} | "
            f"{restored} | {replay(row)} | {t['prompt_n'] - replay(row)} |"
        )
    lines.extend(
        [
            "",
            "## Memory and edited answers",
            "",
            "Checkpoint payload is the median sum of sizes saved during a suffix prime. "
            "RSS is the largest process high-water mark, including mapped files. GPU is the largest "
            "post-case sample for the server process. All memory columns use MiB.",
            "",
            "| Policy | Saved payload | Host RSS | GPU sample | Edited exact | Uncached exact | Responses differ | Old value repeated¹ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        edited = [r for r in group if r["control"]]
        same_question = [r for r in edited if r["kind"] == "edit"]
        old = sum(r["follow"]["answer"].strip() == r["prime_expected"] for r in same_question)
        mismatch = sum(
            r["follow"]["answer"].strip() != r["control"]["answer"].strip() for r in edited
        )
        payload = median(
            sum(mib for _, mib in r["prime"]["trace"]["created"])
            for r in group
            if r["kind"] == "suffix"
        )
        rss = max(r["process_rss_high_water_mib"] for r in group)
        gpu = max((r["gpu_snapshot_mib"] or 0 for r in group), default=0) or "unavailable"
        lines.append(
            f"| {arm} | {payload:.1f} | {rss:.0f} | {gpu} | {sum(map(exact, edited))}/{len(edited)} | "
            f"{sum(exact(r, 'control') for r in edited)}/{len(edited)} | {mismatch} | {old}/{len(same_question)} |"
        )
    lines += [
        "",
        "¹ Only the six edits with an unchanged question have an old answer to that question. "
        "Each of the twelve edited prompts per policy also has an uncached reference.",
        "",
        "## Every failed follow-up",
        "",
        "Exact grading strips surrounding whitespace. "
        "The token budget is 16. A length stop can prevent the final number from appearing.",
        "",
        "| Policy | Case | Expected | Response | Stop |",
        "|---|---|---:|---|---|",
    ]
    for r in rows:
        if not exact(r):
            answer = r["follow"]["answer"].replace("\n", " ↵ ").replace("|", "∣").replace("`", "'")
            lines.append(
                f"| {r['arm']} | {r['id']} | {r['expected']} | `{answer or '(empty)'}` | {r['follow']['finish']} |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rendered = summarize(load(args.input))
    if args.check:
        require(rendered == REPORT.read_text(), "Report is stale")
        print("Checkpoint inputs, traces, controls and report verified.")
    elif args.input == ARCHIVE:
        REPORT.write_text(rendered)
    else:
        print(rendered, end="")
