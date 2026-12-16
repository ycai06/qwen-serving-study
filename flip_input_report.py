"""Verify uncached counterfactuals and report first-token rankings offline."""

import argparse
import json
import math
import random
import re
from pathlib import Path

from checkpoint_bench import FLAGS, ROOT
from flip_bench import POLICIES, fingerprint
from flip_inputs import examples
from flip_request import TOP_K, first_candidates
from report import require

ARCHIVE = ROOT / "results/flip/inputs"
REPORT = ROOT / "docs/flip-inputs.md"
POSITIONS = {
    "stock": [13, 865, 1377],
    "extra": [13, 865, 1313, 1377],
    "shift32": [13, 865, 1349],
    "shift68": [13, 865, 1313],
}


def schedule():
    """Reconstruct each fresh server's initial check and shuffled scored run."""
    for i, policy in enumerate(POLICIES):
        items = examples()
        yield policy, False, items[0]
        random.Random(9745 + i).shuffle(items)
        for case in items:
            yield policy, True, case


def validate_config(config):
    require(config["experiment"] == "inputs", "Wrong experiment")
    require(config["flags"] == FLAGS, "Unexpected server flags")
    weights = json.loads((ROOT / "results/checkpoints/weights.json").read_text())
    require(config["weights"] == weights, "Wrong weight manifest")
    require(isinstance(config["gpu"], str) and config["gpu"].strip(), "Missing GPU")
    binaries = {
        "llama-server",
        "libllama-server-impl.so",
        "libllama.so",
        "libggml-cpu.so",
        "libggml-cuda.so",
    }
    hashes = config["hashes"]
    require(
        binaries <= hashes.keys()
        and all(re.fullmatch("[0-9a-f]{64}", hashes[name]) for name in binaries),
        "Incomplete build fingerprints",
    )


def validate_row(row, policy, scores, case):
    require(
        row["policy"] == policy and row["scores"] is scores and row["id"] == case["id"],
        "Unexpected diagnostic order or scoring mode",
    )
    require(row["sha256"] == fingerprint(case["prompt"]), "Prompt drift")
    require(
        type(row["cache_n"]) is int and row["cache_n"] == 0 and row["restored"] == [],
        "Uncached diagnostic reused state",
    )
    require(
        row["prompt_n"] == 1381 and row["created"] == POSITIONS[policy],
        "Unexpected prompt length or saved positions",
    )
    require(math.isfinite(row["seconds"]) and row["seconds"] > 0, "Invalid time")
    require(row["finish"] in ("stop", "length"), "Unexpected completion status")
    require(isinstance(row["answer"], str) and row["answer"].strip(), "Missing answer")
    if not scores:
        require(row["top"] == [], "Unscored request has token scores")
        return
    # Apply the same length, ordering, finiteness and unique token ID checks
    # as collection. The pinned vocabulary encodes individual digits as 15–24.
    top = first_candidates({"logprobs": {"content": [{"top_logprobs": row["top"]}]}})
    for token in top:
        if 15 <= token["id"] <= 24 or re.fullmatch("[0-9]", token["token"]):
            require(token["token"] == str(token["id"] - 15), "Digit token mismatch")
    require(
        top[0]["token"] and row["answer"].startswith(top[0]["token"]),
        "Answer disagrees with leading token",
    )


def load(path):
    validate_config(json.loads((path / "config.json").read_text()))
    data = {}
    with (path / "rows.jsonl").open() as stream:
        for (policy, scores, case), line in zip(schedule(), stream, strict=True):
            row = json.loads(line)
            validate_row(row, policy, scores, case)
            data[policy, scores, case["id"]] = row
    return data


def answer(row):
    return row["answer"].strip().replace("|", "&#124;").replace("\n", " ↵ ")


def rank(row, digit):
    return next(
        (str(i) for i, t in enumerate(row["top"], 1) if t["token"] == digit),
        f">{TOP_K}",
    )


def margin(row):
    scores = {t["token"]: t["logprob"] for t in row["top"]}
    if "1" not in scores or "5" not in scores:
        return "—"
    return f"{scores['1'] - scores['5']:+.3f}"


def summarize(path):
    data = load(path)
    cases = examples()
    lines = [
        "# What changes the answer to item_59()?",
        "",
        (
            "The selected file asks for the value returned by `item_59()`, which is 100. "
            "Its name and zero-based position both contain 59. We varied the identifier, "
            "location and return value independently, then repeated the design with 95 "
            "new distractor values. All requests processed 1,381 tokens without reuse."
        ),
        "",
        "## Does asking for scores change the original answer?",
        "",
        (
            "Each policy received the original prompt once without scores and once in the "
            "shuffled scored run. Ranks refer to the first generated token. The gap is "
            "log P(1) − log P(5) in natural log units. A positive gap favors 1 over 5. "
            "These scores describe the first digit only. The scored request also "
            "explicitly disables backend sampling."
        ),
        "",
        "| Policy | Without scores | With scores | Rank of 1 | Rank of 5 | Gap |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for policy in POLICIES:
        plain = data[policy, False, "original"]
        scored = data[policy, True, "original"]
        lines.append(
            f"| {policy} | {answer(plain)} | {answer(scored)} | "
            f"{rank(scored, '1')} | {rank(scored, '5')} | {margin(scored)} |"
        )
    agreements = sum(
        answer(data[p, False, "original"]) == answer(data[p, True, "original"])
        for p in POLICIES
    )
    lines.extend(
        [
            "",
            f"Both runs returned the same answer for {agreements} of {len(POLICIES)} policies.",
            "",
            "## Changing the name or moving the definition",
            "",
            (
                "These stock requests all target a function returning 100. Renaming swaps "
                "the identifiers 59 and 41 and updates the question. Moving swaps the entire "
                "target definition with the one at position 27. The replica changes only "
                "the other return values in this comparison."
            ),
            "",
            "| Change | Name | Position | Answer | Rank of 1 | Rank of 5 | Gap |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for key, change in [
        ("original", "None"),
        ("rename", "Rename"),
        ("move", "Move"),
        ("rename-move", "Rename and move"),
        ("replica-original", "New distractors"),
    ]:
        row = data["stock", True, key]
        case = next(c for c in cases if c["id"] == key)
        lines.append(
            f"| {change} | `item_{case['target']}` | {position(case)} | {answer(row)} | "
            f"{rank(row, '1')} | {rank(row, '5')} | {margin(row)} |"
        )
    original, renamed, moved = (
        answer(data["stock", True, key]) for key in ("original", "rename", "move")
    )
    lines.extend(
        [
            "",
            (
                f"Stock returned `{original}` on the selected prompt, `{renamed}` after "
                f"renaming alone and `{moved}` after moving alone. The correct answer "
                "remained 100 in all three cases."
            ),
            "",
            "## All scored requests",
            "",
            (
                "Each cell shows the answer followed by the rank of the expected first digit "
                "in parentheses. A rank of 1 does not guarantee the remaining digits. "
                f"Ranks beyond the top {TOP_K} are unknown and a missing gap is shown as a dash."
            ),
            "",
            "| Background | Name | Position | Expected | Stock | Extra | Shift 32 | Shift 68 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for case in cases:
        key = case["id"]
        cells = [
            "Replica" if key.startswith("replica-") else "Selected",
            f"`item_{case['target']}`",
            str(position(case)),
            case["expected"],
        ]
        for policy in POLICIES:
            row = data[policy, True, key]
            cells.append(f"{answer(row)} ({rank(row, case['expected'][0])})")
        lines.append("| " + " | ".join(cells) + " |")
    exact = sum(
        data[p, True, c["id"]]["answer"].strip() == c["expected"]
        for p in POLICIES
        for c in cases
    )
    lines.extend(
        [
            "",
            f"{exact} of {len(cases) * len(POLICIES)} scored answers matched the expected integer exactly.",
            "",
            "## Limits",
            "",
            (
                "The 24 variants share just two source backgrounds. One was selected because "
                "stock had already failed on it. Each scored cell is a single observation. "
                "Policy and request order differ, and the unscored check always runs first. "
                "The scores help locate a change in the output distribution but cannot "
                "establish a copying rule, a numerical cause or a population error rate."
            ),
        ]
    )
    if path == ARCHIVE:
        lines.extend(
            [
                "",
                (
                    "[Prompts](../flip_inputs.py) · [Runner](../flip_bench.py) · "
                    "[Configuration](../results/flip/inputs/config.json) · [Rows](../results/flip/inputs/rows.jsonl)"
                ),
            ]
        )
    return "\n".join(lines) + "\n"


def position(case):
    name = f"def item_{case['target']}():"
    return (case["prompt"].splitlines().index(name) - 1) // 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = summarize(args.input)
    if args.check:
        require(REPORT.read_text(encoding="utf-8") == text, "Input report is stale")
    elif args.input == ARCHIVE:
        REPORT.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
