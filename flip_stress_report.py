"""Check four selected prompts across the uncached CUDA schedule sweep."""

import argparse
import json
import math
from collections import Counter
from html import escape
from pathlib import Path

import flip_control_report as controls
from checkpoint_bench import ROOT
from flip_bench import fingerprint
from flip_bisect_report import load_config
from flip_stress import POLICIES, SPLITS, cases, schedule
from report import require

ARCHIVE = ROOT / "results/flip/stress"
REPORT = ROOT / "docs/flip-stress.md"


def validate(rows, *, kv16=False):
    selected = cases()
    require(
        [c["id"] for c in selected]
        == ["original", "heldout-011", "heldout-212", "rename"]
        and all(c["expected"] == "100" for c in selected),
        "Unexpected selected cases",
    )
    require(
        len(set(SPLITS)) == len(SPLITS) == 45 and SPLITS[0] is None,
        "Wrong schedule grid",
    )
    data = {}
    for row, (block, split, policy, case) in zip(
        rows, schedule(kv16=kv16), strict=True
    ):
        require(
            type(row["block"]) is int
            and row["block"] == block
            and type(row["split"]) is type(split)
            and row["split"] == split
            and row["policy"] == policy
            and row["id"] == case["id"],
            "Wrong stress order",
        )
        require(
            row["sha256"] == fingerprint(case["prompt"])
            and row["target"] == case["target"]
            and row["expected"] == case["expected"],
            "Prompt or label drift",
        )
        require(
            type(row["cache_n"]) is int
            and row["cache_n"] == 0
            and row["prompt_n"] == 1381
            and row["created"] == row["restored"] == [],
            "Unexpected cache state or prompt length",
        )
        expected = (
            [13, 852, 512, 4] if split is None else [13, 852, 516 - split, split - 4, 4]
        )
        batches = controls.prompt_batches(row)
        require(
            batches == expected
            and all(type(v) is int and v == 1 for v in row["batches"][len(batches) :]),
            "Wrong prefill or generation batches",
        )
        raw = row["raw"]
        require(
            row["scores"] is False
            and row["top"] == []
            and isinstance(raw, list)
            and len(raw) == 2
            and all(
                type(v) in (int, float) and math.isfinite(v) for v in [*raw, row["gap"]]
            )
            and row["gap"] == raw[0] - raw[1],
            "Bad first-token diagnostics",
        )
        require(
            row["finish"] in ("stop", "length")
            and isinstance(row["answer"], str)
            and row["answer"].strip()
            and type(row["seconds"]) in (int, float)
            and math.isfinite(row["seconds"])
            and row["seconds"] > 0,
            "Invalid answer or timing",
        )
        first = row["answer"][0]
        if first in ("1", "5"):
            require(
                row["gap"] >= 0 if first == "1" else row["gap"] <= 0,
                "Digit contradicts logits",
            )
        key = case["id"], policy, split
        require(key not in data, "Duplicate intervention")
        data[key] = row
    require(len(data) == (180 if kv16 else 720), "Incomplete sweep")
    return data


def load(path):
    load_config(path, "stress")
    with (path / "rows.jsonl").open() as stream:
        return validate(map(json.loads, stream))


def answer(row):
    return row["answer"].strip()


def show(text):
    return (
        escape(text).replace("|", "&#124;").replace("\n", " ↵ ").replace("`", "&#96;")
    )


def metrics(data, ids, policy):
    hits = gains = losses = flips = 0
    wrong = Counter()
    for key in ids:
        baseline = answer(data[key, policy, None])
        for split in SPLITS:
            row = data[key, policy, split]
            value = answer(row)
            exact = value == row["expected"]
            stock = answer(data[key, "stock", split]) == row["expected"]
            hits += exact
            gains += exact and not stock
            losses += stock and not exact
            flips += value != baseline
            if not exact:
                wrong[value] += 1
    return hits, gains, losses, flips, wrong


def label(split):
    return "None" if split is None else str(split)


def replay(data):
    earlier = controls.load(controls.ARCHIVE)
    same = matches = 0
    for split in SPLITS:
        condition = "no-write" if split is None else f"split-{split}"
        batches, gap, reply, _ = earlier[condition, "stock", False]
        row = data["original", "stock", split]
        require(controls.prompt_batches(row) == batches, "Control schedule mismatch")
        same += answer(row) == reply
        matches += row["gap"] == gap
    mmq = json.loads((ROOT / "results/flip/mmq/summary.json").read_text())
    paired = []
    for previous in mmq["rows"]:
        if previous["capture"] or previous["name"] not in ("baseline", "all"):
            continue
        policy = "whole" if previous["name"] == "all" else "stock"
        split = {"stock": None, "extra": 68}[previous["policy"]]
        current = data["original", policy, split]
        require(
            previous["sha256"] == current["sha256"]
            and controls.prompt_batches(previous) == controls.prompt_batches(current),
            "Incompatible MMQ control",
        )
        paired.append((previous, current))
    require(len(paired) == 4, "Missing MMQ comparisons")
    exact = sum(answer(a) == answer(b) for a, b in paired)
    logits = sum(a["raw"] == b["raw"] for a, b in paired)
    lines = [
        "## Earlier controls",
        "",
        (
            f"On the original prompt, stock matched {same}/45 full answers and "
            f"{matches}/45 recorded digit gaps from the earlier plain no-write sweep. "
            "Gaps are compared before display rounding. The controls came from a separate build."
        ),
        "",
        (
            "For the original at offsets None and 68, stock and whole also have matching "
            "schedules in the earlier MMQ probe with capture off (baseline and all). "
            f"Full answers matched in {exact}/4 pairs and both recorded logits in {logits}/4."
        ),
        "",
        (
            "The earlier precision test used checkpoint writes. Its extra policy has the same "
            "prefill cuts as stock with offset 68 here. This table compares full answers on the "
            "two selected files. The earlier kv16 failure has no matching precision setting here."
        ),
        "",
        "| File | Earlier policy | Current policy | Offset | Earlier | Current |",
        "|---|---|---|---:|---:|---:|",
    ]
    with (ROOT / "results/flip/validation/rows.jsonl").open() as stream:
        saved = [
            r
            for r in map(json.loads, stream)
            if r["id"] in ("heldout-011", "heldout-212")
        ]
    for key in ("heldout-011", "heldout-212"):
        for old, policy, split in (
            ("stock", "stock", None),
            ("extra", "stock", 68),
            ("v16", "v16", None),
        ):
            (prior,) = [r for r in saved if r["id"] == key and r["policy"] == old]
            current = data[key, policy, split]
            require(prior["sha256"] == current["sha256"], "Wrong validation control")
            lines.append(
                f"| {key} | {old} | {policy} | {label(split)} | {show(answer(prior))} | {show(answer(current))} |"
            )
    return lines


def summarize(path):
    data = load(path)
    ids = [c["id"] for c in cases()]
    lines = [
        "# How often does one extra prefill cut change the full answer?",
        "",
        (
            "Four selected prompts each have the answer 100. The original asks for item_59. "
            "Rename changes its name to item_41. The other two files were selected for errors "
            "in the earlier precision test. These 720 requests cover four prompts, four policies "
            "and 45 schedules. They are repeated measurements on selected inputs."
        ),
        "",
        (
            "All requests are greedy, with checkpoint writes, reuse and API score logging disabled. "
            "The reference schedule processes 13 + 852 + 512 + 4 tokens. Each of 44 alternatives "
            "splits only the 512-token batch. Offsets count tokens remaining after the added cut. "
            "Offset 68 makes the split 448 + 64."
        ),
        "",
        (
            "Stock uses Q8_0 keys and values. Whole requests one CUDA block per output tile "
            "on eligible quantized matrix multiplies. V16 uses F16 values. Both combines the "
            "two changes. The diagnostic build differs from the standalone flag build."
        ),
        "",
        "## Full responses",
        "",
        (
            "Changed compares each added cut with the same policy and prompt without an added cut. "
            "Exact counts stripped full answers equal to 100 across all 45 schedules. Gains and "
            "losses compare against stock on the same schedule and prompt. A gain means only "
            "the variant was correct. A loss means only stock was correct."
        ),
        "",
        "| Prompt | Policy | Changed | Exact | Gains | Losses | Wrong answers (count) |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for group, keys in [("All", ids), *((key, [key]) for key in ids)]:
        for policy in POLICIES:
            hits, gains, losses, flips, wrong = metrics(data, keys, policy)
            failures = (
                ", ".join(f"{show(text)} ({n})" for text, n in sorted(wrong.items()))
                or "—"
            )
            if policy == "stock":
                gains = losses = "—"
            lines.append(
                f"| {group} | {policy} | {flips}/{44 * len(keys)} | {hits}/{45 * len(keys)} | {gains} | {losses} | {failures} |"
            )
    lines.extend(
        [
            "",
            "## Original prompt",
            "",
            (
                "Gap is the first-step raw logit for 1 minus the logit for 5. The minimum favors "
                "1 least relative to 5. Other digits can compete and later tokens can change. "
                "The full answer is graded independently."
            ),
            "",
            "| Policy | Minimum gap | Offsets at minimum | Maximum gap |",
            "|---|---:|---|---:|",
        ]
    )
    for policy in POLICIES:
        gaps = {s: data["original", policy, s]["gap"] for s in SPLITS}
        low = min(gaps.values())
        offsets = ", ".join(label(s) for s, g in gaps.items() if g == low)
        lines.append(
            f"| {policy} | {low:+.5f} | {offsets} | {max(gaps.values()):+.5f} |"
        )
    lines.extend(
        [
            "",
            "Each cell gives the full answer followed by the digit gap.",
            "",
            "| Offset | Stock | Whole | V16 | Both |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for split in SPLITS:
        group = [data["original", p, split] for p in POLICIES]
        cells = [f"{show(answer(r))} ({r['gap']:+.3f})" for r in group]
        lines.append("| " + " | ".join([label(split), *cells]) + " |")
    lines.extend(
        [
            "",
            *replay(data),
            "",
            "## Limits",
            "",
            (
                "These cuts were chosen for diagnosis. Their frequencies do not represent a traffic "
                "distribution. A stable answer across this grid cannot establish invariance to other "
                "batch shapes, prompts or devices. The sweep does not measure serving speed."
            ),
        ]
    )
    if path == ARCHIVE:
        lines.extend(
            [
                "",
                (
                    "[Collector](../flip_stress.py) · [Raw rows](../results/flip/stress/rows.jsonl) · "
                    "[Earlier controls](flip-controls.md) · [Precision test](flip-validation.md)"
                ),
            ]
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = summarize(args.input)
    if args.check:
        require(REPORT.read_text() == result, "Stale stress report")
    elif args.input == ARCHIVE:
        REPORT.write_text(result)
    else:
        print(result, end="")
