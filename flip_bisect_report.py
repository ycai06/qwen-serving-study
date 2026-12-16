"""Replay the adaptive first-digit search without running inference."""

import argparse
import hashlib
import json
import math
import re
import struct
from pathlib import Path

from checkpoint_bench import FLAGS, ROOT
from flip_bench import fingerprint
from flip_bisect import LENGTH, NAME, REGIONS, SIZE, WIDTH
from flip_inputs import examples
from flip_request import first_candidates
from report import require

ARCHIVE = ROOT / "results/flip/bisect"
REPORT = ROOT / "docs/flip-bisect.md"
MODES = ("baseline", "one-tile")


def gap(row):
    return row["raw"][0] - row["raw"][1]


def digit_scores(row):
    top = first_candidates({"logprobs": {"content": [{"top_logprobs": row["top"]}]}})
    probs = {}
    for item in top:
        ident, text = item["id"], item["token"]
        if 15 <= ident <= 24 or re.fullmatch("[0-9]", text):
            require(text == str(ident - 15), "Digit token mismatch")
        probs[ident] = item["logprob"]
    return probs


def validate_request(row, case, batches=(13, 852, 512, 4)):
    require(
        row["id"] == case["id"] and row["sha256"] == fingerprint(case["prompt"]),
        "Wrong prompt",
    )
    require(
        row["prompt_n"] == LENGTH
        and row["batches"] == list(batches)
        and all(type(v) is int for v in row["batches"])
        and type(row["cache_n"]) is int
        and row["cache_n"] == 0
        and row["created"] == row["restored"] == [],
        "Wrong prefill trace",
    )
    require(
        row["finish"] == "length"
        and type(row["seconds"]) in (int, float)
        and math.isfinite(row["seconds"])
        and row["seconds"] > 0,
        "Unexpected completion",
    )
    raw = row["raw"]
    require(
        isinstance(raw, list)
        and len(raw) == 2
        and all(type(v) in (int, float) and math.isfinite(v) for v in raw),
        "Bad raw scores",
    )
    probs = digit_scores(row)
    top = row["top"]
    require(
        top[0]["token"] and row["answer"] == top[0]["token"], "Unexpected first token"
    )
    if 16 in probs and 20 in probs:
        require(abs(probs[16] - probs[20] - gap(row)) <= 1e-4, "Inconsistent logit gap")
    elif 16 in probs:
        require(
            gap(row) >= probs[16] - top[-1]["logprob"] - 1e-4,
            "Missing 5 contradicts gap",
        )
    elif 20 in probs:
        require(
            gap(row) <= top[-1]["logprob"] - probs[20] + 1e-4,
            "Missing 1 contradicts gap",
        )


def validate(rows, edge):
    case = examples()[0]
    index = 0
    by_bounds = {}

    def take(kind, a, b):
        nonlocal index
        require(index < len(rows), "Incomplete search")
        row = rows[index]
        index += 1
        require(
            type(row["start"]) is int
            and type(row["end"]) is int
            and (row["kind"], row["start"], row["end"]) == (kind, a, b),
            f"Unexpected trial {index} in search",
        )
        validate_request(row, case)
        require(re.fullmatch("[a-f0-9]{64}", row["tensor"]), "Bad tensor digest")
        reference = by_bounds.setdefault((a, b), row)
        require(reference["tensor"] == row["tensor"], "Repeated bounds changed digest")
        return row

    regions = [take("region", a * WIDTH, b * WIDTH) for a, b in REGIONS]
    initial = regions[0]["answer"]
    require(initial != regions[-1]["answer"], "Endpoints do not bracket a change")
    low, high = 0, SIZE
    search = []
    while high - low > 1:
        pivot = (low + high) // 2
        trial = take("search", 0, pivot)
        search.append(trial)
        if trial["answer"] == initial:
            low = pivot
        else:
            high = pivot
    require(
        by_bounds[0, low]["tensor"] != by_bounds[0, high]["tensor"],
        "Identical adjacent tensors",
    )
    confirmations = []
    for bound in (high, low, low, high):
        row = take("confirm", 0, bound)
        require(
            row["answer"] == by_bounds[0, bound]["answer"],
            "Adjacent decisions did not repeat",
        )
        confirmations.append(row)
    position, channel = divmod(low, WIDTH)
    single = take("single", low, high)
    require(
        single["tensor"] != regions[0]["tensor"], "Single replacement equals baseline"
    )
    token = take("token", position * WIDTH, (position + 1) * WIDTH)
    require(index == len(rows), "Unexpected rows after token replacement")
    for field, value in (("index", low), ("token", position), ("channel", channel)):
        require(
            type(edge[field]) is int and edge[field] == value, "Wrong edge coordinates"
        )
    for field in ("before", "after"):
        v = edge[field]
        require(
            type(v) in (int, float)
            and math.isfinite(v)
            and abs(v) <= 3.4028234663852886e38
            and struct.unpack("<f", struct.pack("<f", v))[0] == v,
            "Invalid float32 edge value",
        )
    require(edge["before"] != edge["after"], "Edge values identical")
    return regions, search, confirmations, single, token


def verify_capture(capture, rows, edge):
    tensors = []
    for mode in MODES:
        with (capture / f"stock-{mode}-1" / (NAME + ".bin")).open("rb") as stream:
            data = stream.read(SIZE * 4)
        require(len(data) == SIZE * 4, "Truncated MMQ capture")
        tensors.append(memoryview(data))
    original, donor = tensors
    for row in rows:
        a, b = row["start"] * 4, row["end"] * 4
        digest = hashlib.sha256(original[:a])
        digest.update(donor[a:b])
        digest.update(original[b:])
        require(digest.hexdigest() == row["tensor"], "Replacement differs from capture")
    for key, buf in zip(("before", "after"), tensors, strict=True):
        require(
            struct.unpack_from("<f", buf, 4 * edge["index"])[0] == edge[key],
            "Edge differs from capture",
        )


def load_config(path, experiment):
    config = json.loads((path / "config.json").read_text())
    require(
        config["experiment"] == experiment and config["flags"] == FLAGS,
        "Wrong experiment",
    )
    require(
        config["weights"]
        == json.loads((ROOT / "results/checkpoints/weights.json").read_text()),
        "Wrong weights",
    )
    for binary in (
        "llama-server",
        "libllama-server-impl.so",
        "libllama.so",
        "libggml-cpu.so",
        "libggml-cuda.so",
    ):
        require(
            re.fullmatch("[0-9a-f]{64}", config["hashes"].get(binary, "")),
            "Missing binary digest",
        )
    return config


def load(path, capture=None):
    config = load_config(path, "bisect")
    edge = json.loads((path / "edge.json").read_text())
    rows = [json.loads(line) for line in (path / "rows.jsonl").read_text().splitlines()]
    validated = validate(rows, edge)
    if path.resolve() == ARCHIVE.resolve():
        mmq = json.loads((ROOT / "results/flip/mmq/summary.json").read_text())
        require(
            config["hashes"] == mmq["config"]["hashes"], "Archived MMQ build mismatch"
        )
        for mode, endpoint in zip(
            MODES, (validated[0][0], validated[0][-1]), strict=True
        ):
            (source,) = [
                r
                for r in mmq["rows"]
                if r["policy"] == "stock" and r["name"] == mode and r["capture"]
            ]
            require(
                endpoint["tensor"] == source["hashes"][NAME],
                "Endpoint digest differs from MMQ capture",
            )
    if capture is not None:
        verify_capture(capture, rows, edge)
    return edge, validated


def result(row):
    return f"`{row['answer']}` | {gap(row):+.5f}"


def summarize(path, capture=None):
    edge, (regions, search, confirmations, single, token) = load(path, capture)
    low = edge["index"]
    baseline = regions[0]["answer"]
    high_token = confirmations[0]["answer"]
    lines = [
        "# One adjacent change in a projection replacement experiment",
        "",
        (
            f"With the first {low:,} float32 values replaced, the model began with `{baseline}`. "
            f"Replacing one more value produced `{high_token}`. That value is at prompt position "
            f"{edge['token']:,}, channel {edge['channel']:,} of `{NAME}` "
            f"({edge['before']:.9g} → {edge['after']:.9g}). Indices start at zero."
        ),
        "",
        (
            "All requests used the stock batch schedule 13 + 852 + 512 + 4 on the same "
            "uncached prompt. The donor was the stock one-tile MMQ capture. Each request "
            "replaced the entire first-layer projection, taking the specified interval from "
            "the donor and every other value from the captured stock baseline. Generation "
            "stopped after one token. The expected integer was `100`. The gap is the raw logit "
            "for `1` minus that for `5`."
        ),
        "",
        "## Direct replacements on the baseline",
        "",
        "| Donor interval | First token | Gap |",
        "|---|---:|---:|",
    ]
    for (a, b), row in zip(REGIONS, regions, strict=True):
        label = "None" if a == b else f"Prompt positions {a:,}–{b - 1:,}"
        lines.append(f"| {label} | {result(row)} |")
    lines.extend(
        [
            f"| Only scalar {low:,} | {result(single)} |",
            f"| Only position {edge['token']:,} (all {WIDTH:,} channels) | {result(token)} |",
            "",
            (
                f"Replacing only that scalar {'changed' if single['answer'] != baseline else 'preserved'} "
                f"the baseline token. Replacing its entire position "
                f"{'changed' if token['answer'] != baseline else 'preserved'} it. "
                "These direct tests leave earlier values at baseline. The adjacent comparison "
                "below uses the donor prefix in both requests."
            ),
            "",
            "## Adjacent prefix checks",
            "",
            (
                f"Starting with zero and {SIZE:,} donor values, the search tested {len(search)} "
                "midpoints in flat position-major order. It moved the lower bound when the first "
                "token matched baseline and the upper bound otherwise. The final bounds were "
                "retested in high, low, low, high order."
            ),
            "",
            "| Donor prefix length | First token | Gap |",
            "|---:|---:|---:|",
            *(f"| {r['end']:,} | {result(r)} |" for r in confirmations),
            "",
            (
                "This search finds one adjacent transition along a chosen sequence of synthetic "
                "states. It does not assume a monotonic response or establish the earliest or "
                "only transition. A change in the first digit cannot establish the full answer. "
                "The archived checks replay the decisions and compare repeated tensor hashes. "
                "Reconstructing the intermediate tensors and checking both scalar values requires "
                "the original local MMQ captures."
            ),
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--capture",
        type=Path,
        help="Optionally verify all tensor hashes against local MMQ dumps",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = summarize(args.input, args.capture)
    if args.check:
        require(text == REPORT.read_text(), "Stale bisection report")
    elif args.input == ARCHIVE:
        REPORT.write_text(text)
    else:
        print(text, end="")
