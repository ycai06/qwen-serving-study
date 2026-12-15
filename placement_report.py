"""Reconstruct inputs and verify paired trials before summarizing placement results."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from checkpoint_bench import FLAGS, ROOT
from cpu_sessions import digest
from placement import KINDS, POLICIES, cases, fingerprint, order
from report import require

ARCHIVE = ROOT / "results/placement"
REPORT = ROOT / "docs/placement-results.md"


def validate_request(item, prime=None):
    t, trace = item["timings"], item["trace"]
    cached, processed = t["cache_n"], t["prompt_n"]
    total = cached + processed
    require(math.isfinite(item["seconds"]) and item["seconds"] > 0, "Invalid time")
    require(processed > 0 and t["predicted_n"] > 0, "Invalid token count")
    require(0 <= cached <= trace["shared"] <= total, "Impossible prefix")
    if prime is None:
        require(not cached and not trace["restored"], "Unexpected state reuse")
    else:
        positions = [p for p, _ in prime["trace"]["created"]]
        if trace["restored"]:
            require(
                trace["restored"] == [cached] and cached in positions, "Unknown restore"
            )
        require(
            trace["shared"] <= prime["timings"]["prompt_n"],
            "Shared prefix exceeds prime",
        )
    for pos, size in trace["created"]:
        require(0 < pos <= total and math.isfinite(size) and size > 0, "Bad snapshot")
    return total


def validate_positions(row, length, total):
    require(length == total == 1381, "Unexpected sweep length")
    offsets = {
        "stock": [516, 4],
        "extra": [516, 68, 4],
        "shift68": [516, 68],
        "shift32": [516, 32],
    }
    positions = [p for p, _ in row["prime"]["trace"]["created"]]
    require(
        positions == [13] + [length - off for off in offsets[row["policy"]]],
        "Unexpected prime positions",
    )
    trace = row["follow"]["trace"]
    limit = min(trace["shared"], total - 1)
    nearest = max((pos for pos in positions if pos <= limit), default=None)
    require(
        nearest is not None
        and trace["restored"] == [nearest]
        and row["follow"]["timings"]["cache_n"] == nearest,
        "Expected nearest usable restore",
    )


def load(path, generator=cases, *, all_controls=False):
    config = json.loads((path / "config.json").read_text())
    require(config["flags"] == FLAGS and config["ubatch"] == 512, "Configuration drift")
    require(
        config["patch_sha256"] == digest(ROOT / "patches/placement.patch"),
        "Wrong patch",
    )
    require(
        config["weights"]
        == json.loads((ROOT / "results/checkpoints/weights.json").read_text()),
        "Wrong weights",
    )
    data = {}
    labels = {}
    with (path / "trials.jsonl").open() as stream:
        block = 0
        while True:
            items = generator(block)
            for policy in order(block):
                for index, case in enumerate(items):
                    line = next(stream, None)
                    if line is None:
                        require(
                            block > 0
                            and block % 4 == 0
                            and index == 0
                            and policy == order(block)[0],
                            "Incomplete policy order cycle",
                        )
                        return config, block, data, labels
                    row = json.loads(line)
                    key = (block, policy, case["kind"])
                    require(
                        (row["block"], row["policy"], row["kind"]) == key
                        and key not in data,
                        "Wrong trial order",
                    )
                    require(row["sha256"] == fingerprint(case), "Input drift")
                    require(
                        ("control" in row) == (policy == "stock" or all_controls),
                        "Wrong control schedule",
                    )
                    length = validate_request(row["prime"])
                    total = validate_request(row["follow"], row["prime"])
                    if policy == "stock" or all_controls:
                        require(
                            validate_request(row["control"]) == total,
                            "Control length differs",
                        )
                    if generator is cases:
                        validate_positions(row, length, total)
                    data[key] = row
                    labels[block, case["kind"]] = case
            block += 1


def seconds(row):
    return row["prime"]["seconds"] + row["follow"]["seconds"]


def answer(item):
    return item["answer"].strip()


def summarize(path):
    config, n, data, labels = load(path)
    lines = [
        "# Moving the final checkpoint",
        "",
        (
            f"{n} random 96-function files, {len(data):,} matched two-request trials and "
            f"{n * len(KINDS):,} uncached controls. Each prime has 1,381 tokens. The GPU, driver and "
            f"memory reported by nvidia-smi were {config['gpu']}."
            + (
                " Other desktop workloads shared this machine. "
                "[Design](placement-protocol.md) · [Patch](../patches/placement.patch) · "
                "[Configuration](../results/placement/config.json) · [Trials](../results/placement/trials.jsonl)"
                if path == ARCHIVE
                else ""
            )
        ),
        "",
        "## How much time did each policy save?",
        "",
        (
            "For each file, subtract the variant’s total time from stock time, including the uncached "
            "first request. Cells show median milliseconds saved and the number of faster files in "
            "parentheses. Positive values favor the variant. Distance 1 edits the last function. "
            "Question changes only the requested function. Repeat resends an identical prompt."
        ),
        "",
        "| Distance from end | Stock total (ms) | Extra | Shift 68 | Shift 32 |",
        "|---|---:|---:|---:|---:|",
    ]
    follow, tokens, outcomes, failures, payload = [], [], [], [], []
    for kind in KINDS:
        groups = [[data[b, p, kind] for b in range(n)] for p in POLICIES]
        stock = groups[0]
        cells = [kind, f"{1000 * median(map(seconds, stock)):.0f}"]
        latency = [kind, f"{1000 * median(r['follow']['seconds'] for r in stock):.0f}"]
        counts = [kind]
        for group in groups:
            frequency = Counter(r["follow"]["timings"]["prompt_n"] for r in group)
            counts.append(
                str(next(iter(frequency)))
                if len(frequency) == 1
                else ", ".join(
                    f"{tokens} ({count})" for tokens, count in sorted(frequency.items())
                )
            )
        for group in groups[1:]:
            diffs = [seconds(a) - seconds(b) for a, b in zip(stock, group, strict=True)]
            cells.append(
                f"{1000 * median(diffs):+.0f} ({sum(v > 0 for v in diffs)}/{n})"
            )
            differences = [
                a["follow"]["seconds"] - b["follow"]["seconds"]
                for a, b in zip(stock, group, strict=True)
            ]
            latency.append(f"{1000 * median(differences):+.0f}")
        lines.append("| " + " | ".join(cells) + " |")
        follow.append("| " + " | ".join(latency) + " |")
        tokens.append("| " + " | ".join(counts) + " |")
    for policy in POLICIES:
        rows = [r for (b, p, k), r in data.items() if p == policy]
        positions = rows[0]["prime"]["trace"]["created"]
        payload.append(
            f"| {policy} | {', '.join(str(pos) for pos, _ in positions)} | "
            f"{median(sum(m for _, m in r['prime']['trace']['created']) for r in rows):.1f} | "
            f"{1000 * median(r['prime']['seconds'] for r in rows):.0f} |"
        )
        exact = stale = disagreement = prime_correct = 0
        for r in rows:
            b, k = r["block"], r["kind"]
            label = labels[b, k]
            reply = answer(r["follow"])
            control = answer(data[b, "stock", k]["control"])
            correct = reply == label["expected"]
            prime_correct += answer(r["prime"]) == label["prime_expected"]
            exact += correct
            stale += k.isdigit() and reply == label["prime_expected"]
            disagreement += reply != control
            if (
                not correct
                or answer(r["prime"]) != label["prime_expected"]
                or reply != control
            ):
                failures.append(
                    f"- File {b}, {policy}, distance {k}. Prime returned `{answer(r['prime'])}` "
                    f"(expected `{label['prime_expected']}`), follow-up returned `{reply}` "
                    f"(expected `{label['expected']}`), stock control returned `{control}`."
                )
        outcomes.append(
            f"| {policy} | {prime_correct}/{len(rows)} | {exact}/{len(rows)} | "
            f"{stale}/{n * (len(KINDS) - 2)} | {disagreement} |"
        )
    controls = sum(
        answer(data[b, "stock", k]["control"]) == label["expected"]
        for (b, k), label in labels.items()
    )
    lines.extend(
        [
            "",
            "## Follow-up savings alone",
            "",
            "Median paired milliseconds saved, excluding the prime. The stock column gives absolute time.",
            "",
            "| Distance | Stock (ms) | Extra | Shift 68 | Shift 32 |",
            "|---|---:|---:|---:|---:|",
            *follow,
            "",
            "## Input tokens processed on the follow-up",
            "",
            "Counts include unchanged and new tokens. When files differ, parentheses show the number of files at each token count.",
            "",
            "| Distance | Stock | Extra | Shift 68 | Shift 32 |",
            "|---|---:|---:|---:|---:|",
            *tokens,
            "",
            "## What the server saved",
            "",
            (
                "All prime positions are checked against the traces. Payload sums serialized checkpoint "
                "sizes within a prime. It does not measure peak device memory."
            ),
            "",
            "| Policy | Saved positions | Median payload (MiB) | Median prime (ms) |",
            "|---|---|---:|---:|",
            *payload,
            "",
            "## Exact integer checks",
            "",
            (
                f"Stock uncached follow-ups scored {controls}/{len(labels)}. Each policy is compared with "
                "the same uncached response. Old answers count value edits only. Questions share source "
                "files and many labels repeat. These checks cover lookup behavior only."
            ),
            "",
            "| Policy | Prime exact | Follow-up exact | Old answers | Different from uncached |",
            "|---|---:|---:|---:|---:|",
            *outcomes,
            "",
            *failures,
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = summarize(args.input)
    if args.check:
        require(REPORT.read_text() == text, "Placement report is stale")
    elif args.input == ARCHIVE:
        REPORT.write_text(text)
    else:
        print(text, end="")
