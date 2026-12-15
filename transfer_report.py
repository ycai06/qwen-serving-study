"""Score cached and uncached answers under the same placement policy."""

import argparse
from pathlib import Path

from checkpoint_bench import ROOT
from placement import POLICIES
from placement_report import answer, load
from report import require
from transfer import MODULES, tasks

ARCHIVE = ROOT / "results/transfer"
REPORT = ROOT / "docs/transfer-results.md"


def scores(group):
    cached = uncached = changed = helped = hurt = stale = 0
    for row, case in group:
        a, b = answer(row["follow"]), answer(row["control"])
        expected = case["expected"]
        cached += a == expected
        uncached += b == expected
        changed += a != b
        helped += a == expected and b != expected
        hurt += a != expected and b == expected
        stale += a == case["prime_expected"]
    return cached, uncached, changed, helped, hurt, stale


def summarize(path):
    _, n, data, labels = load(path, tasks, all_controls=True)
    questions = [(b, m) for b in range(n) for m in MODULES]
    unique = len({labels[b, m]["follow"] for b, m in questions})
    varied = sum(
        len({answer(data[b, p, m]["control"]) for p in POLICIES}) > 1
        for b, m in questions
    )
    observations = [
        (data[b, p, m], labels[b, m]) for b, m in questions for p in POLICIES
    ]
    total = len(observations)
    cached, uncached, changed, helped, hurt, _ = scores(observations)
    lines = [
        "# Do the same answers survive cache reuse?",
        "",
        (
            f"{n} pairs of expressions for each of three CPython excerpts. All policies see "
            "the same pairs. Each follow-up has a separate uncached copy under the same policy. "
            "A grammar permits only signed decimal integers. We compare the full stripped response "
            "against the Python result."
            + (
                " [Design](placement-protocol.md) · [Generator](../transfer.py) · "
                "[Trials](../results/transfer/trials.jsonl)"
                if path == ARCHIVE
                else ""
            )
        ),
        "",
        "## Follow-up accuracy and disagreement",
        "",
        (
            f"Across {unique} distinct follow-up prompts, {total} policy comparisons yielded "
            f"{cached} correct cached answers and {uncached} correct controls. Of {changed} "
            f"changes, {helped} helped, {hurt} hurt and {changed - helped - hurt} left both answers "
            f"wrong. Even without reuse, the policies disagreed on {varied} of {len(questions)} "
            "question instances. These comparisons reuse prompts across policies."
        ),
        "",
        (
            "Changed counts different strings. Helped means only the cached answer was correct. "
            "Hurt means only the uncached answer was correct. Both answers can differ and still "
            "be wrong. Old counts a cached answer matching the previous question’s label, which "
            "can also occur by chance."
        ),
        "",
        "| Module | Policy | Cached exact | Uncached exact | Changed | Helped | Hurt | Old |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for module in MODULES:
        for p in POLICIES:
            group = [(data[b, p, module], labels[b, module]) for b in range(n)]
            a, b, c, d, e, f = scores(group)
            lines.append(
                f"| {module} | {p} | {a}/{n} | {b}/{n} | {c} | {d} | {e} | {f} |"
            )
    lines.extend(
        [
            "",
            (
                "The same excerpts recur across trials. The cached request always precedes its "
                "uncached control. Token batching, execution order and numerical differences can all "
                "affect the result. These observations do not identify a cache correctness defect."
            ),
            "",
            "## Repeating one synthetic failure",
            "",
            (
                "In the published position sweep, file 27 at distance 37 produced 59 instead of 100 on the "
                "stock uncached prime. This separate probe repeats the exact prompt without a grammar "
                "in each block. Only one distinct example is represented. The prime asks for item_59(), whose return value is 100. All primes start without cache reuse."
            ),
            "",
            "| Policy | Prime correct | Prime returned 59 | Cached follow-up correct |",
            "|---|---:|---:|---:|",
        ]
    )
    for p in POLICIES:
        rows = [data[b, p, "37"] for b in range(n)]
        primes = [answer(r["prime"]) for r in rows]
        exact = sum(answer(r["follow"]) == labels[0, "37"]["expected"] for r in rows)
        lines.append(
            f"| {p} | {primes.count('100')}/{n} | {primes.count('59')} | {exact}/{n} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = summarize(args.input)
    if args.check:
        require(REPORT.read_text() == text, "Transfer report is stale")
    elif args.input == ARCHIVE:
        REPORT.write_text(text)
    else:
        print(text, end="")
