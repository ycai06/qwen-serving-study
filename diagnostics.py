"""Check and summarize two exploratory runs, independent of the main experiment."""

import argparse
import itertools
import json
import re
from pathlib import Path
from statistics import median

import holdout
from format_probe import INTEGER
from report import ARCHIVE, ROOT, require
from session_probe import POLICIES, SEEDS, questions


def session_curves(rows):
    curves = {}
    for r in rows:
        key = (r["arm"], r["seed"])
        require(key not in curves, "Duplicated session")
        turns = r["turns"]
        require(len(turns) == 7, "Truncated session")
        require(turns[0]["timings"]["cache_n"] == 0, "Unexpected session carryover")
        for turn, (_, label) in zip(turns, questions(r["seed"]), strict=True):
            require(turn["expected"] == label, "Session label changed")
        curves[key] = list(itertools.accumulate(t["seconds"] for t in turns))
    require(set(curves) == set(itertools.product(POLICIES, SEEDS)), "Unmatched sessions")
    return curves


def session_table(rows):
    curves = session_curves(rows)
    lines = [
        "# Does the extra checkpoint pay for itself?",
        "",
        "These two exploratory checks were designed after seeing the first two-turn results. "
        "They use the same instrumented build and runtime settings as the [main study](protocol.md).",
        "",
        "## One file, seven requests",
        "",
        "Four different random modules each receive one uncached request and six sequential "
        "follow-ups. All turns send the source plus the current question. No history is appended. "
        "Times below include the first request. The two policies run in opposite order across two blocks. "
        "Each row compares cumulative sums within the same four modules.",
        "",
        "| Follow-ups so far | Stock median, s | Extra median, s | Median paired saving, s | Extra faster |",
        "|---:|---:|---:|---:|---:|",
    ]
    for step in range(7):
        stock, extra = [[curves[arm, seed][step] for seed in SEEDS] for arm in POLICIES]
        savings = [a - b for a, b in zip(stock, extra, strict=True)]
        wins = sum(s > 0 for s in savings)
        lines.append(
            f"| {step} | {median(stock):.3f} | {median(extra):.3f} | {median(savings):+.3f} | {wins}/4 |"
        )
    lines += ["", "### Exact answers and replay behavior", ""]
    for arm in POLICIES:
        sessions = [r["turns"] for r in rows if r["arm"] == arm]
        correct = sum(t["answer"].strip() == t["expected"] for turns in sessions for t in turns)
        counts = [t["timings"]["prompt_n"] for turns in sessions for t in turns[1:]]
        token_range = (
            str(min(counts)) if min(counts) == max(counts) else f"{min(counts)}–{max(counts)}"
        )
        lines.append(f"- {arm} scored {correct}/28. Follow-ups processed {token_range} tokens.")
    return lines + [
        "",
        "The crossover depends on workload, setup time and hardware. Four matched modules "
        "are enough to inspect those runs individually. [Session data](../results/checkpoints/sessions.jsonl)",
        "",
    ]


def format_table(rows):
    labels = {c["id"]: c["expected"] for c in holdout.cases()}
    expected = set(itertools.product(POLICIES, labels, (None, INTEGER)))
    found = {(r["arm"], r["id"], r["grammar"]) for r in rows}
    require(found == expected and len(rows) == len(found), "Missing or duplicated format control")
    lines = [
        "## Does forcing an integer fix the library examples?",
        "",
        "The first study used a 16-token limit. Some responses started explaining the code and ran out "
        "of room. This diagnostic repeats the same [three expressions](holdout.md) with and without "
        "an integer grammar. The rule accepts signed decimal integers and has no answer key. Each pair "
        "gets a new prime and an uncached copy of the follow-up. Free text runs first in every pair.",
        "",
        "| Policy | Module | Format | Expected | Cached response | Uncached response |",
        "|---|---|---|---:|---|---|",
    ]
    for r in rows:
        label = labels[r["id"]]
        require(label == r["expected"], "Unexpected format-probe label")
        require(not r["control"]["timings"]["cache_n"], "Reference used cached state")
        results = []
        for step in ("follow", "control"):
            answer = r[step]["answer"].strip()
            if r["grammar"]:
                require(re.fullmatch(r"-?[0-9]+", answer), "Invalid constrained answer")
            result = answer if re.fullmatch(r"-?[0-9]+", answer) else f"other ({r[step]['finish']})"
            results.append(result)
        mode = "integer" if r["grammar"] else "free"
        lines.append(f"| {r['arm']} | {r['id']} | {mode} | {label} | {results[0]} | {results[1]} |")
    lines += [
        "",
        "A well-formed integer can still be wrong. Repeated runs of these examples "
        "do not increase the number of distinct questions. [Full responses](../results/checkpoints/format.jsonl)",
    ]
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    sessions, formats = [
        [json.loads(line) for line in (args.input / filename).read_text().splitlines()]
        for filename in ["sessions.jsonl", "format.jsonl"]
    ]
    output = "\n".join(session_table(sessions) + format_table(formats)) + "\n"
    target = ROOT / "docs/diagnostics.md"
    if args.check:
        require(output == target.read_text(), "Diagnostics report is stale")
        print("Session and format diagnostics verified.")
    elif args.input == ARCHIVE:
        target.write_text(output)
    else:
        print(output, end="")
