"""Match every GPU session to its archived CPU counterpart."""

import argparse
from pathlib import Path
from statistics import median

from checkpoint_bench import FLAGS, ROOT
from cpu_report import ARCHIVE as CPU
from cpu_report import load, paired, sustained
from cpu_sessions import MODES, POLICIES, SIZES
from report import require

ARCHIVE = ROOT / "results/hybrid"
REPORT = ROOT / "docs/hybrid-results.md"


def summarize(path, cpu_path=CPU):
    cpu, files, baseline = load(cpu_path)
    gpu, n, data = load(path, flags=FLAGS)
    require(
        n == files and data.keys() == baseline.keys(), "Different files or schedule"
    )
    for key in ("binary_sha256", "patch_sha256", "weights", "cpu"):
        require(cpu[key] == gpu[key], f"Unmatched {key}")
    for key, turns in data.items():
        for a, b in zip(turns, baseline[key], strict=True):
            require(a["sha256"] == b["sha256"], "Unmatched input")
    rows, orders, breakdown, answers = [], [], [], []
    for size in SIZES:
        for mode in MODES:
            summaries = []
            flips = []
            for dataset in (baseline, data):
                sessions = [
                    [dataset[b, arm, size, mode] for arm in POLICIES]
                    for b in range(2 * n)
                ]
                curves = [paired(*pair) for pair in sessions]
                averages = [
                    [(x + y) / 2 for x, y in zip(a, b, strict=True)]
                    for a, b in zip(curves[::2], curves[1::2], strict=True)
                ]
                summaries.append(median(c[-1] for c in averages))
                stock_first = [curve[-1] for curve in curves[::2]]
                extra_first = [curve[-1] for curve in curves[1::2]]
                flips.append(
                    sum(
                        a * b < 0 for a, b in zip(stock_first, extra_first, strict=True)
                    )
                )
            orders.append(
                f"| {size} | {mode} | {median(stock_first):+.2f} | "
                f"{median(extra_first):+.2f} | {flips[1]}/{n} | {flips[0]}/{n} |"
            )
            leads = [sustained(c) for c in averages]
            counts = ", ".join(
                f"{i or 'none'} ({leads.count(i)})"
                for i in [*range(1, 8), None]
                if i in leads
            )
            rows.append(
                f"| {size} | {mode} | {summaries[0]:+.2f} | {summaries[1]:+.2f} | "
                f"{sum(c[-1] > 0 for c in averages)}/{n} | {counts} |"
            )
            stats = [median(c[i] for c in averages) for i in range(7)]
            breakdown.append(
                f"| {size} | {mode} | " + " | ".join(f"{v:+.2f}" for v in stats) + " |"
            )
            for index, arm in enumerate(POLICIES):
                turns = [t for pair in sessions for t in pair[index]]
                correct = sum(t["answer"].strip() == t["expected"] for t in turns)
                stale = sum(
                    t["edit"] and t["answer"].strip() == pair[index][i - 1]["expected"]
                    for pair in sessions
                    for i, t in enumerate(pair[index])
                )
                answers.append(
                    f"| {size} | {mode} | {arm} | {correct}/{len(turns)} | {stale} |"
                )
    return "\n".join(
        [
            f"# The same {n * len(SIZES)} files with GPU offload",
            "",
            (
                f"GPU, driver and memory reported by nvidia-smi were {gpu['gpu']}. "
                f"The host used an {gpu['cpu']}. This replay matches all {len(data) * 7:,} prompt hashes "
                "to the CPU run and checks the server executable and weight hashes. "
                "Separate runs cannot isolate hardware effects from changes in background load."
            ),
            *(
                [
                    "",
                    (
                        "The archived runs took place on different days. "
                        "[CPU study](cpu-results.md) · [Protocol](placement-protocol.md) · "
                        "[Configuration](../results/hybrid/config.json) · "
                        "[Raw sessions](../results/hybrid/sessions.jsonl)"
                    ),
                ]
                if path == ARCHIVE and cpu_path == CPU
                else []
            ),
            "",
            "## Seven-request savings from adding the checkpoint",
            "",
            (
                "Subtract extra time from stock time within a file and order, average the two orders, "
                "then take the median across files. Positive seconds favor extra. The last two columns "
                "refer to the hybrid setup. A sustained lead starts on the first request where the "
                "cumulative saving stays positive through request 7. Parentheses give file counts."
            ),
            "",
            "| Functions | Pattern | CPU (s) | Hybrid (s) | Hybrid wins | First sustained lead |",
            "|---:|---|---:|---:|---:|---|",
            *rows,
            "",
            "## Did the winner change when the order reversed?",
            "",
            (
                "The first two numeric columns show median hybrid savings over seven requests "
                "in each policy order. A flip means each policy won once on the same file. "
                "Ties do not count. A flip can reflect ordinary timing variation as well as "
                "execution order because the stock-first run always came first."
            ),
            "",
            "| Functions | Pattern | Stock first (s) | Extra first (s) | Hybrid flips | CPU flips |",
            "|---:|---|---:|---:|---:|---:|",
            *orders,
            "",
            "## Hybrid cumulative savings by request (seconds)",
            "",
            (
                "Request 1 is uncached. Mixed sessions edit a middle function on request 4 and the "
                "penultimate function on request 6. Other follow-ups change only the question."
            ),
            "",
            "| Functions | Pattern | 1 | 2 | 3 | 4 | 5 | 6 | 7 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
            *breakdown,
            "",
            "## Hybrid answer checks",
            "",
            (
                "Old answers count edited requests returning the previous target value. Repeats reuse "
                "the same prompts. These are synthetic lookups with short integer answers."
            ),
            "",
            "| Functions | Pattern | Policy | Exact | Old answers |",
            "|---:|---|---|---:|---:|",
            *answers,
            "",
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--cpu", type=Path, default=CPU, help="Matching CPU run directory"
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = summarize(args.input, args.cpu)
    if args.check:
        require(text == REPORT.read_text(), "Hybrid report is stale")
    elif args.input == ARCHIVE and args.cpu == CPU:
        REPORT.write_text(text)
    else:
        print(text, end="")
