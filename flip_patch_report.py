"""Check and summarize one-token activation swaps on the selected item_59 prompt."""

import argparse
import json
import math
import re
from collections import defaultdict
from itertools import groupby
from pathlib import Path

from checkpoint_bench import FLAGS, ROOT
from flip_bench import fingerprint
from flip_inputs import examples
from flip_patch import LENGTH, RANGES, interventions
from flip_request import first_candidates
from report import require

ARCHIVE = ROOT / "results/flip/swaps"
REPORT = ROOT / "docs/flip-swaps.md"
BATCHES = {"stock": [13, 852, 512, 4], "extra": [13, 852, 448, 64, 4]}


def schedule():
    for policy in BATCHES:
        for kind, region, keys in interventions():
            yield policy, kind, region, [list(key) for key in keys]


def gap(row):
    return row["raw"][0] - row["raw"][1]


def validate_row(row, expected, case):
    require(
        (row["policy"], row["kind"], row["region"], row["keys"]) == expected,
        "Unexpected swap schedule",
    )
    require(
        row["id"] == case["id"] and row["sha256"] == fingerprint(case["prompt"]),
        "Wrong swap input",
    )
    require(
        row["prompt_n"] == LENGTH
        and row["batches"] == BATCHES[row["policy"]]
        and type(row["cache_n"]) is int
        and row["cache_n"] == 0
        and row["restored"] == []
        and row["created"] == [],
        "Unexpected batch or checkpoint trace",
    )
    require(row["finish"] == "length", "Expected one generated token")
    require(math.isfinite(row["seconds"]) and row["seconds"] > 0, "Bad elapsed time")
    raw = row["raw"]
    require(
        isinstance(raw, list)
        and len(raw) == 2
        and all(type(x) in (int, float) and math.isfinite(x) for x in raw),
        "Missing or invalid raw logits",
    )
    top = first_candidates({"logprobs": {"content": [{"top_logprobs": row["top"]}]}})
    require(
        top[0]["token"] and row["answer"] == top[0]["token"], "First token mismatch"
    )
    scores = {}
    for item in top:
        token, ident = item["token"], item["id"]
        if 15 <= ident <= 24 or re.fullmatch("[0-9]", token):
            require(token == str(ident - 15), "Digit ID mismatch")
        scores[ident] = item["logprob"]
    if 16 in scores and 20 in scores:
        require(abs(gap(row) - (scores[16] - scores[20])) <= 1e-4, "Logit gap mismatch")
    elif 16 in scores or 20 in scores:
        # A candidate missing from the top ten cannot outrank the last one.
        low = top[-1]["logprob"]
        if 16 in scores:
            require(gap(row) >= scores[16] - low - 1e-4, "Missing 5 contradicts gap")
        else:
            require(gap(row) <= low - scores[20] + 1e-4, "Missing 1 contradicts gap")


def load(path):
    config = json.loads((path / "config.json").read_text())
    require(
        config["experiment"] == "interventions" and config["flags"] == FLAGS,
        "Unexpected swap experiment",
    )
    require(
        config["weights"]
        == json.loads((ROOT / "results/checkpoints/weights.json").read_text()),
        "Wrong weight manifest",
    )
    for name in (
        "llama-server",
        "libllama-server-impl.so",
        "libllama.so",
        "libggml-cpu.so",
        "libggml-cuda.so",
    ):
        require(
            re.fullmatch("[0-9a-f]{64}", config["hashes"].get(name, "")),
            "Missing build digest",
        )
    case = examples()[0]
    require(
        case["id"] == "original" and case["expected"] == "100", "Reference case changed"
    )
    data = defaultdict(list)
    with (path / "rows.jsonl").open() as stream:
        for expected in schedule():
            line = next(stream, None)
            require(line is not None, "Incomplete swap schedule")
            row = json.loads(line)
            validate_row(row, expected, case)
            data[expected[:3]].append(row)
        require(next(stream, None) is None, "Unexpected extra swap")
    return data


def span(start, end):
    return str(start) if start == end else f"{start}–{end}"


def ranges(numbers):
    runs = groupby(enumerate(numbers), key=lambda t: t[1] - t[0])
    result = []
    for _, group in runs:
        values = [v for _, v in group]
        result.append(span(values[0], values[-1]))
    return ", ".join(result)


def region_label(region):
    start, stop = RANGES[region]
    return f"{region} ({span(start, stop - 1)})"


def token(row):
    return row["answer"].replace("|", "&#124;").replace("\n", " ↵ ")


def summarize(path):
    data = load(path)
    lines = [
        "# Which activation swaps change the first token?",
        "",
        (
            "Every request asks for the value of `item_59()` on the same selected file. "
            "The correct integer is `100`. Generation stops after one token. A leading `1` "
            "alone cannot establish that the full answer would be correct. "
            "The gap is the raw logit for `1` minus the logit for `5`. "
            "Positive gaps favor `1` over `5`."
        ),
        "",
        "## Does writing back the same activation change the decision?",
        "",
        (
            "Base runs with the callback but no replacements. Self writes back the recipient’s "
            "own captured layer 35 residual across the full prompt. Both request API scores. "
            "This control covers one layer only. No request wrote or restored a prompt checkpoint."
        ),
        "",
        "| Recipient | Prompt batches | Base token | Base gap | Self token | Self gap | Same raw pair |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for policy, batches in BATCHES.items():
        (base,) = data[policy, "base", "all"]
        (self_row,) = data[policy, "self", "all"]
        same = "yes" if base["raw"] == self_row["raw"] else "no"
        lines.append(
            f"| {policy} | {' + '.join(map(str, batches))} | {token(base)} | {gap(base):+.4f} | "
            f"{token(self_row)} | {gap(self_row):+.4f} | {same} |"
        )
    lines.extend(
        [
            "",
            "## Single-layer residual swaps",
            "",
            (
                "Stock receives extra’s saved values and extra receives stock’s. For each region "
                "we replaced `l_last` at one layer per request. Layer indices and prompt positions "
                "are zero-based and inclusive. The last column groups changed layers by their "
                "new first token. Each change is relative to the recipient’s base."
            ),
            "",
            (
                "**Partial swaps overwrite the whole tensor.** Positions outside the named region "
                "receive the recipient’s previously captured baseline values. The regions overlap. "
                "These comparisons cannot isolate an individual token’s natural contribution."
            ),
            "",
            "| Recipient | Region (positions) | Changed | Gap range | New token and layers |",
            "|---|---|---:|---:|---|",
        ]
    )
    for (policy, kind, region), rows in data.items():
        if kind != "swap":
            continue
        base = data[policy, "base", "all"][0]
        changed = defaultdict(list)
        for r in rows:
            if r["answer"] != base["answer"]:
                changed[token(r)].append(r["keys"][0][1])
        count = sum(map(len, changed.values()))
        layers = (
            " · ".join(f"`{t}` at {ranges(indices)}" for t, indices in changed.items())
            or "—"
        )
        lines.append(
            f"| {policy} | {region_label(region)} | {count}/{len(rows)} | "
            f"{min(map(gap, rows)):+.3f} to {max(map(gap, rows)):+.3f} | {layers} |"
        )
    groups = data["stock", "router", "all"]
    headers = [span(r["keys"][0][1], r["keys"][-1][1]) for r in groups]
    lines.extend(
        [
            "",
            "## Router scores fixed across multiple layers",
            "",
            (
                "Each cell gives the first token and gap for a layer range. Bold marks a token "
                "change from base. Each request clamps all 256 `ffn_moe_logits` scores at every "
                "listed layer, using the same donor and baseline rule as above. Later gates in "
                "that range cannot respond freely to earlier swaps. A group effect does not "
                "identify a single decisive layer or expert."
            ),
            "",
            "| Recipient | Region (positions) | " + " | ".join(headers) + " |",
            "|---|---|" + "---:|" * len(headers),
        ]
    )
    for (policy, kind, region), rows in data.items():
        if kind != "router":
            continue
        base = data[policy, "base", "all"][0]
        cells = []
        for row in rows:
            label = token(row)
            if row["answer"] != base["answer"]:
                label = f"**{label}**"
            cells.append(f"{label} ({gap(row):+.3f})")
        lines.append(
            f"| {policy} | {region_label(region)} | " + " | ".join(cells) + " |"
        )
    lines.extend(
        [
            "",
            (
                "All interventions reuse one prompt and two captured runs. The archive records "
                "the requested replacements, decisions and scores. The activation buffers stay local, "
                "so offline checks cannot verify their contents or reproduce the forward passes."
            ),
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
        require(text == REPORT.read_text(), "Swap report is stale")
    elif args.input == ARCHIVE:
        REPORT.write_text(text)
    else:
        print(text, end="")
