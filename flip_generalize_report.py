"""Verify complete balanced cycles of the independent CUDA patch test."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

from checkpoint_bench import FLAGS, ROOT
from flip_bench import fingerprint
from flip_generalize import POLICIES, STRATA, lookups, schedule
from placement import ORDERS
from report import require
from transfer import MODULES

ARCHIVE = ROOT / "results/flip/generalize"
REPORT = ROOT / "docs/flip-generalize.md"
PER_BLOCK = len(POLICIES) * (17 + 3 * len(MODULES))


def validate_config(config):
    require(
        config["experiment"] == "generalize" and config["flags"] == FLAGS,
        "Unexpected experiment or flags",
    )
    require(
        config["weights"]
        == json.loads((ROOT / "results/checkpoints/weights.json").read_text()),
        "Weight manifest mismatch",
    )
    for binary in (
        "llama-server",
        "libllama-server-impl.so",
        "libllama.so",
        "libggml-cpu.so",
        "libggml-cuda.so",
    ):
        require(
            re.fullmatch("[a-f0-9]{64}", config["hashes"].get(binary, "")),
            f"Missing build digest for {binary}",
        )


def check_case(case):
    entries = re.findall(
        r"^def item_(\d+)\(\):\n    return (\d{3})$", case["prompt"], re.MULTILINE
    )
    pos, target, kind = case["position"], case["target"], case["kind"]
    require(
        len(entries) == 96
        and {int(k) for k, _ in entries} == set(range(96))
        and len({v for _, v in entries}) == 96
        and 10 <= pos <= 95
        and 10 <= int(target) <= 95
        and entries[pos] == (target, case["expected"])
        and case["prompt"].endswith(f"What does item_{target}() return?"),
        "Lookup label or position mismatch",
    )
    if kind in STRATA:
        require(
            (str(pos) == target) == kind.startswith("ordered-")
            and (case["expected"] == "100") == kind.endswith("-100"),
            "Wrong lookup stratum",
        )


def check_row(row, block, policy, task):
    key, kind, prompt, expected, reuse, _ = task
    require(
        type(row["block"]) is int
        and row["block"] == block
        and row["policy"] == policy
        and row["id"] == key
        and row["kind"] == kind
        and row["reuse"] is reuse,
        "Wrong request order or stage",
    )
    require(
        row["sha256"] == fingerprint(prompt) and row["expected"] == expected,
        "Wrong prompt or label",
    )
    require(
        all(type(row[k]) is int for k in ("prompt_n", "cache_n", "predicted_n"))
        and row["prompt_n"] > 0
        and 0 < row["predicted_n"] <= 16
        and (row["cache_n"] > 0 if reuse else row["cache_n"] == 0),
        "Invalid token counts or cache reuse",
    )
    if kind not in MODULES:
        require(row["prompt_n"] == 1381, "Wrong lookup length")
    require(
        row["finish"] in ("stop", "length") and isinstance(row["answer"], str),
        "Invalid completion",
    )
    seconds = row["seconds"]
    require(
        type(seconds) in (float, int) and math.isfinite(seconds) and seconds > 0,
        "Invalid request time",
    )


def validate(rows):
    blocks, remainder = divmod(len(rows), PER_BLOCK)
    require(
        not remainder and 0 < blocks <= 64 and blocks % 4 == 0,
        "Expected complete four-block cycles up to 64 blocks",
    )
    cases, data, prompts = {}, {}, set()
    stream = iter(rows)
    for block in range(blocks):
        tasks = schedule(block)
        items = lookups(block)
        require(
            len(tasks) * len(POLICIES) == PER_BLOCK
            and Counter(c["kind"] for c in items)
            == {"original": 1, **dict.fromkeys(STRATA, 4)},
            "Incomplete block",
        )
        for case in items:
            check_case(case)
            if case["kind"] != "original":
                cases[block, case["id"]] = case
                prompts.add(case["prompt"])
        for index in ORDERS[block % 4]:
            policy = POLICIES[int(index)]
            for task in tasks:
                row = next(stream)
                check_row(row, block, policy, task)
                group = data.setdefault((block, row["id"]), {})
                require(policy not in group, "Duplicate policy")
                group[policy] = row
        for module in MODULES:
            prime, follow, control = [
                data[block, module + "-" + stage]
                for stage in ("prime", "follow", "control")
            ]
            for policy in POLICIES:
                f = follow[policy]
                require(
                    f["cache_n"] <= prime[policy]["prompt_n"]
                    and f["cache_n"] + f["prompt_n"] == control[policy]["prompt_n"],
                    "Inconsistent cached and uncached lengths",
                )
    require(
        len(cases) == len(prompts) == 16 * blocks
        and all(c["prompt"] not in prompts for c in items if c["kind"] == "original"),
        "Duplicate or leaked lookup",
    )
    return blocks, cases, data


def load(path):
    validate_config(json.loads((path / "config.json").read_text()))
    with (path / "rows.jsonl").open() as stream:
        return validate([json.loads(line) for line in stream])


def answer(row):
    return row["answer"].strip()


def correct(row):
    return answer(row) == row["expected"]


def paired(pairs):
    exact = gains = losses = changed = 0
    times, savings = [], []
    for base, variant in pairs:
        a, b = correct(base), correct(variant)
        exact += b
        gains += b and not a
        losses += a and not b
        changed += answer(base) != answer(variant)
        times.append(variant["seconds"])
        savings.append(base["seconds"] - variant["seconds"])
    return exact, gains, losses, changed, 1000 * median(times), 1000 * median(savings)


def accuracy_rows(data, keys, label):
    for policy in POLICIES:
        exact, gains, losses, _, ms, saved = paired(
            (data[k]["stock"], data[k][policy]) for k in keys
        )
        delta = f"{saved:+.1f}"
        if policy == "stock":
            gains = losses = delta = "—"
        yield f"| {label} | {policy} | {exact}/{len(keys)} | {gains} | {losses} | {ms:.1f} | {delta} |"


def errors(cases, data, keys, policy):
    counts = Counter()
    for key in keys:
        row, case = data[key][policy], cases[key]
        if correct(row):
            continue
        suffix = answer(row) == case["target"]
        position = answer(row) == str(case["position"])
        counts[suffix, position] += 1
    return [
        counts[k] for k in [(True, True), (True, False), (False, True), (False, False)]
    ]


def summarize(path):
    blocks, cases, data = load(path)
    header = [
        "| Group | Policy | Exact | Gains | Losses | Median ms | Saved ms |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    lines = [
        "# Does changing CUDA reduction order help on new files?",
        "",
        (
            f"Each policy saw **{len(cases):,} distinct fresh files** in {blocks} complete blocks "
            f"({blocks // 4} balanced cycles, target 64 blocks). Each process answered 16 new "
            "lookups, one selected replay and three library tasks with three requests each. "
            "The same inputs and request order were used across policies within a block."
        ),
        "",
        (
            "Stock uses Q8_0 keys and values. Whole requests one block per output tile on the "
            "patched CUDA Stream-K path. V16 changes only values to F16. Both combines those "
            "changes. All policies keep stock checkpointing and use the same patched binary."
        ),
        "",
        "## Fresh lookup accuracy and latency",
        "",
        (
            "Each 96-function prompt has 1,381 tokens and no reused state. Each group crosses "
            "ordered or permuted names with an answer fixed at 100 or sampled from 101–999. "
            "Exact means the stripped answer matches the label. Gains count cases only the "
            "variant got right and losses count cases only stock got right. Times include "
            "wrong answers and cover the entire request. Saved time is the median of paired "
            "stock minus variant times. Positive values favor the variant."
        ),
        "",
        *header,
        *accuracy_rows(data, list(cases), "All"),
    ]
    patterns = []
    for kind in STRATA:
        keys = [k for k, c in cases.items() if c["kind"] == kind]
        lines.extend(accuracy_rows(data, keys, kind))
        for policy in POLICIES:
            counts = errors(cases, data, keys, policy)
            patterns.append(
                f"| {kind} | {policy} | {sum(counts)} | "
                + " | ".join(map(str, counts))
                + " |"
            )
    lines.extend(
        [
            "",
            "## What do wrong answers match?",
            "",
            (
                "Suffix means the number in the queried function name. Position is the zero-based "
                "definition index. Both are two digits. They coincide in ordered files and always "
                "differ in permuted files. The four categories partition the errors. A match alone "
                "cannot establish how the model produced the answer."
            ),
            "",
            "| Group | Policy | Wrong | Both | Suffix only | Position only | Neither |",
            "|---|---|---:|---:|---:|---:|---:|",
            *patterns,
            "",
            "## Selected original",
            "",
            (
                f"Each policy answered one identical prompt {blocks} times. The correct answer for "
                "`item_59()` is 100. The replay is excluded from the fresh-file estimates."
            ),
            "",
            "| Policy | Correct | Returned 59 | Other |",
            "|---|---:|---:|---:|",
        ]
    )
    for policy in POLICIES:
        replies = [answer(data[b, "original"][policy]) for b in range(blocks)]
        hits, copied = replies.count("100"), replies.count("59")
        lines.append(
            f"| {policy} | {hits}/{blocks} | {copied} | {blocks - hits - copied} |"
        )
    keys = [(b, m + "-follow") for b in range(blocks) for m in MODULES]
    unique = len({data[k]["stock"]["sha256"] for k in keys})
    lines.extend(
        [
            "",
            "## CPython paired controls",
            "",
            (
                f"Each policy saw {len(keys)} pairs from three repeating source excerpts, "
                f"with {unique} distinct follow-up prompts. The cached follow-up reuses a prime. "
                "The uncached control asks the same question with the same integer grammar. "
                "Control order is counterbalanced. Counts include repeated prompts. The aggregate "
                "comparisons below pair policies against stock within each request stage. Times "
                "exclude the prime."
            ),
            "",
            *header,
            *accuracy_rows(data, keys, "Cached"),
            *accuracy_rows(
                data,
                [(b, m + "-control") for b in range(blocks) for m in MODULES],
                "Control",
            ),
            "",
            (
                "Within each policy, changed counts unequal stripped answers. Helped counts "
                "only cached correct and hurt counts only control correct. Two different wrong "
                "answers also count as changed. Prime accuracy is reported separately."
            ),
            "",
            "| Source | Policy | Prime | Cached | Control | Changed | Helped | Hurt |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label in ("All", *MODULES):
        selected = [
            (b, m) for b in range(blocks) for m in MODULES if label in ("All", m)
        ]
        for policy in POLICIES:
            prime, follow, control = [
                [data[b, m + "-" + stage][policy] for b, m in selected]
                for stage in ("prime", "follow", "control")
            ]
            hits, helped, hurt, changed, _, _ = paired(
                zip(control, follow, strict=True)
            )
            n = len(selected)
            lines.append(
                f"| {label} | {policy} | {sum(map(correct, prime))}/{n} | {hits}/{n} | "
                f"{sum(map(correct, control))}/{n} | {changed} | {helped} | {hurt} |"
            )
    lines.extend(
        [
            "",
            "## Limits",
            "",
            (
                "The selected failure informed both interventions. The balanced synthetic mix "
                "does not estimate production accuracy. Requests in a block share order and "
                "machine conditions. Load can affect latency. Repeating library excerpts and "
                "the original cannot establish general quality. The earlier precision study "
                "used a different build and different files. Its results are excluded here."
            ),
        ]
    )
    if path == ARCHIVE:
        lines.extend(
            [
                "",
                (
                    "[Protocol](flip-protocol.md) · [Runner](../flip_generalize.py) · "
                    "[Configuration](../results/flip/generalize/config.json) · "
                    "[Raw rows](../results/flip/generalize/rows.jsonl)"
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
        require(REPORT.read_text() == text, "Stale generalization report")
    elif args.input == ARCHIVE:
        REPORT.write_text(text)
    else:
        print(text, end="")
