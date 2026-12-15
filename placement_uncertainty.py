"""Resample balanced four-file cycles to describe paired two-request savings."""

import argparse
import random
from operator import itemgetter
from statistics import median, quantiles

from checkpoint_bench import ROOT
from placement import ORDERS, POLICIES
from placement_report import ARCHIVE, load, seconds
from report import require

REPORT = ROOT / "docs/placement-uncertainty.md"
DRAWS = 10_000
SEED = 814207
CASES = {
    "question": "New question",
    "1": "Last function edited",
    "repeat": "Exact repeat",
}


def intervals(deltas, files):
    """Use one shared cycle sample per draw for every workload and policy."""
    width = len(ORDERS)
    cycles, remainder = divmod(files, width)
    require(cycles > 0 and not remainder, "Expected complete policy cycles")
    require(all(len(v) == files for v in deltas.values()), "Unmatched file count")
    rng = random.Random(SEED)
    samples = {key: [] for key in deltas}
    blocks = [range(i, i + width) for i in range(0, files, width)]
    for _ in range(DRAWS):
        selected = rng.choices(blocks, k=cycles)
        # Keep all four files, including repeats when a cycle is drawn twice.
        select = itemgetter(*(i for block in selected for i in block))
        for key, values in deltas.items():
            samples[key].append(median(select(values)))

    result = {}
    for key, values in deltas.items():
        cuts = quantiles(samples[key], n=40, method="inclusive")
        result[key] = median(values), cuts[0], cuts[-1]
    return result


def summarize():
    _, files, trials, _ = load(ARCHIVE)
    deltas = {
        (kind, policy): [
            seconds(trials[b, "stock", kind]) - seconds(trials[b, policy, kind])
            for b in range(files)
        ]
        for kind in CASES
        for policy in POLICIES[1:]
    }
    results = intervals(deltas, files)
    cycles = files // len(ORDERS)
    lines = [
        "# How sensitive are two-request savings to the sampled files?",
        "",
        (
            "Each measurement includes the uncached first request and one follow-up. "
            "We subtract the variant’s total wall time from stock time on the same file. "
            "Positive values favor the variant. Negative values favor stock. "
            "[Full sweep](placement-results.md) · [Order design](placement-protocol.md)"
        ),
        "",
        "| Follow-up | Policy | Median saved (ms) | 95% bootstrap interval (ms) |",
        "|---|---|---:|---:|",
    ]
    for (kind, policy), (estimate, low, high) in results.items():
        lines.append(
            f"| {CASES[kind]} | {policy} | {1000 * estimate:+.0f} | "
            f"{1000 * low:+.0f} to {1000 * high:+.0f} |"
        )
    uncertain = [
        f"{policy} ({CASES[kind].lower()})"
        for (kind, policy), (_, low, high) in results.items()
        if low <= 0 <= high
    ]
    if uncertain:
        lines.extend(
            ["", "Intervals spanning zero include " + " and ".join(uncertain) + "."]
        )
    lines.extend(
        [
            "",
            "## How to read the intervals",
            "",
            (
                f"The sweep ran {files} files in {cycles} consecutive cycles of four. "
                "Each cycle contains each policy order once. "
                f"For each of {DRAWS:,} draws, we sampled {cycles} whole cycles with "
                f"replacement and recomputed the median over all {files} file differences, "
                "including duplicates. We used the same draw for all nine comparisons. "
                "This preserves policy pairing, order balance and variation within cycles."
            ),
            "",
            (
                "The limits are the 2.5th and 97.5th percentiles of those medians, "
                "with linear interpolation between ordered values. The point estimate is the "
                "observed median. An interval spanning zero leaves the direction uncertain."
            ),
            "",
            (
                "These descriptive intervals cover three workloads selected after the run. "
                f"They treat the {cycles} cycles as exchangeable and do not adjust for "
                "multiple comparisons. Background GPU load and timing drift can persist "
                "across cycles. The intervals cannot account for systematic bias or predict "
                "results on another machine. They describe median savings, not individual "
                "request latency."
            ),
            "",
            (
                f"Rebuild with `python3 placement_uncertainty.py` using seed {SEED}. "
                "Add `--check` to verify the saved table offline. "
                "[Generator](../placement_uncertainty.py) · "
                "[Raw trials](../results/placement/trials.jsonl)"
            ),
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = summarize()
    if args.check:
        require(
            REPORT.read_text(encoding="utf-8") == text, "Uncertainty report is stale"
        )
    else:
        REPORT.write_text(text, encoding="utf-8")
