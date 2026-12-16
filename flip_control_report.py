"""Verify the uncached item_59 controls and render their first-token decisions."""

import argparse
import json
import math
from collections import Counter
from itertools import accumulate, pairwise
from pathlib import Path

from checkpoint_bench import FLAGS, ROOT
from flip_bench import fingerprint
from flip_controls import controls
from flip_inputs import examples
from flip_request import first_candidates
from report import require

ARCHIVE = ROOT / "results/flip/controls"
REPORT = ROOT / "docs/flip-controls.md"
LENGTH = 1381
OFFSETS = {
    "stock": (516, 4),
    "extra": (516, 68, 4),
    "shift68": (516, 68),
    "shift32": (516, 32),
}


def prompt_batches(row):
    """Keep only the prefix ending at the final prompt token, before generation."""
    batches = row["batches"]
    require(isinstance(batches, list), "Expected a sequence of batch sizes")
    for i, total in enumerate(accumulate(batches)):
        require(type(batches[i]) is int and batches[i] > 0, "Invalid batch size")
        if total == LENGTH:
            return batches[: i + 1]
        require(total < LENGTH, "Batch crosses the end of the prompt")
    raise ValueError("Incomplete prompt batches")


def validate(row, name, policy, env, scores, case):
    require(
        row["condition"] == name
        and row["policy"] == policy
        and row["scores"] is scores,
        "Unexpected condition, policy or score order",
    )
    require(
        row["id"] == case["id"] and row["sha256"] == fingerprint(case["prompt"]),
        "Control prompt changed",
    )
    require(
        row["prompt_n"] == LENGTH and row["cache_n"] == 0 and row["restored"] == [],
        "Wrong prompt length or reused state",
    )
    require(isinstance(row["answer"], str) and row["answer"].strip(), "Missing answer")
    cuts = (
        [] if name == "no-checkpoints" else [13, *(LENGTH - n for n in OFFSETS[policy])]
    )
    if "FLIP_SPLIT" in env:
        cuts = sorted([*cuts, LENGTH - env["FLIP_SPLIT"]])
    batches = prompt_batches(row)
    require(
        batches == [b - a for a, b in pairwise([0, *cuts, LENGTH])],
        "Unexpected prompt schedule",
    )
    require(
        row["created"] == ([] if env.get("FLIP_NO_WRITE") else cuts),
        "Unexpected checkpoint writes",
    )
    raw = row["raw"]
    require(
        isinstance(raw, list)
        and len(raw) == 2
        and all(type(x) in (int, float) and math.isfinite(x) for x in raw),
        "Bad raw logits",
    )
    gap = raw[0] - raw[1]
    if not scores:
        require(row["top"] == [], "Plain request contains scores")
        return batches, gap, False
    top = first_candidates({"logprobs": {"content": [{"top_logprobs": row["top"]}]}})
    by_id = {item["id"]: item for item in top}
    for token_id, digit in [(16, "1"), (20, "5")]:
        if token_id in by_id:
            require(by_id[token_id]["token"] == digit, "Digit token ID mismatch")
    comparable = 16 in by_id and 20 in by_id
    if comparable:
        api = by_id[16]["logprob"] - by_id[20]["logprob"]
        require(abs(api - gap) <= 1e-4, "API and raw score gaps disagree")
    return batches, gap, comparable


def load(path):
    config = json.loads((path / "config.json").read_text())
    require(
        config["experiment"] == "controls" and config["flags"] == FLAGS,
        "Control configuration drift",
    )
    require(
        config["weights"]
        == json.loads((ROOT / "results/checkpoints/weights.json").read_text()),
        "Wrong model manifest",
    )
    case = examples()[0]
    require(
        case["id"] == "original" and case["expected"] == "100",
        "Unexpected reference case",
    )
    rows = {}
    with (path / "rows.jsonl").open() as stream:
        for name, policy, _, env in controls():
            for scores in (False, True):
                line = next(stream, None)
                require(line is not None, f"Missing {name}/{policy} scores={scores}")
                row = json.loads(line)
                batches, gap, checked = validate(row, name, policy, env, scores, case)
                key = name, policy, scores
                require(key not in rows, "Repeated control")
                rows[key] = (batches, gap, row["answer"].strip(), checked)
        require(next(stream, None) is None, "Unexpected trailing controls")
    return rows


def outcomes(values):
    return ", ".join(
        f"`{value}` ({count})" for value, count in sorted(Counter(values).items())
    )


def summarize(path):
    rows = load(path)
    groups = {
        "Checkpoint writes": [],
        "Device, fusion and attention": [],
        "Additional split": [],
    }
    differences = 0
    validated = 0
    splits = []
    for name, policy, _, env in controls():
        batches, plain_gap, plain, _ = rows[name, policy, False]
        _, scored_gap, scored, checked = rows[name, policy, True]
        differences += plain != scored
        validated += checked
        if "FLIP_SPLIT" in env:
            section = "Additional split"
            splits.append((plain, scored))
        elif name in ("normal", "no-write", "no-checkpoints"):
            section = "Checkpoint writes"
        else:
            section = "Device, fusion and attention"
        schedule = " + ".join(map(str, batches))
        groups[section].append(
            f"| {name} | {policy} | {schedule} | `{plain}` | {plain_gap:+.5f} | "
            f"`{scored}` | {scored_gap:+.5f} | {scored_gap - plain_gap:+.5f} |"
        )
    pairs = len(rows) // 2
    lines = [
        "# Which changes affect the first digit of item_59?",
        "",
        (
            f"All {len(rows)} requests used the same 1,381-token prompt. The expected answer was "
            "`100`. Each condition used a fresh server, one warm-up, then an uncached plain request "
            "and an uncached request with API scores. No request restored a checkpoint. "
            "These are repeated measurements of one selected failure."
        ),
        "",
        (
            "The gap is the raw first-token logit of `1` (ID 16) minus that of `5` (ID 20). "
            "Positive values favor `1` over `5`. Other tokens can still win. Δ is the scored gap "
            "minus the plain gap. Batch sizes cover only the prompt and describe server decode calls, "
            "which can be subdivided into smaller physical batches."
        ),
        "",
        (
            f"Answers differed in {differences} of {pairs} plain and scored pairs. Both digits "
            f"appeared in the API top ten for {validated} of {pairs} scored requests. In those "
            "requests, subtracting their log probabilities reproduced the raw gap within 0.0001. "
            "Plain always ran first, so a difference alone cannot identify a logging effect."
        ),
        "",
    ]
    intros = [
        (
            "Normal writes checkpoints. No-write preserves the same batch boundaries while "
            "suppressing checkpoint creation. No-checkpoints disables both the writes and "
            "the checkpoint-driven boundaries."
        ),
        (
            "Precision labels give key cache type, value cache type and flash attention setting, "
            "in that order. The normal hybrid run uses Q8_0 for both caches with flash attention "
            "on. Fusion-off requests disabled CUDA fusion. CPU runs disable GPU offload. "
            "These settings can affect computation within a single fresh prompt."
        ),
        (
            "Each split adds a boundary to the stock schedule with writes suppressed. "
            "The number counts tokens from the end of the prompt. Across the tested offsets, "
            f"plain answers were {outcomes(a for a, _ in splits)} and scored answers were "
            f"{outcomes(b for _, b in splits)}. These offsets are a selected grid."
        ),
    ]
    for (title, table), intro in zip(groups.items(), intros, strict=True):
        lines.extend(
            [
                f"## {title}",
                "",
                intro,
                "",
                "| Condition | Policy | Prompt batches | Plain | Plain gap | Scored | Scored gap | Δ |",
                "|---|---|---|---:|---:|---:|---:|---:|",
                *table,
                "",
            ]
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = summarize(args.input)
    if args.check:
        require(text == REPORT.read_text(), "Control report is stale")
    elif args.input == ARCHIVE:
        REPORT.write_text(text)
    else:
        print(text, end="")
