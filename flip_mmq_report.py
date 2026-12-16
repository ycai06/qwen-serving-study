"""Summarize the first SSM projection probe with only the Python standard library."""

import argparse
import hashlib
import json
import math
import re
from itertools import groupby
from pathlib import Path

from checkpoint_bench import FLAGS, ROOT
from flip_bench import fingerprint
from flip_inputs import examples
from flip_mmq import SHAPES, WEIGHT, conditions
from report import require

SUMMARY = ROOT / "results/flip/mmq/summary.json"
REPORT = ROOT / "docs/flip-mmq.md"
SOURCE = "final_output-0"
DEST = "linear_attn_out-0"
POLICIES = ("stock", "extra")
NAMES = tuple(name for policy, name, _ in conditions() if policy == "stock")
BATCHES = {"stock": [13, 852, 512, 4], "extra": [13, 852, 448, 64, 4]}
REGIONS = ((0, 865), (865, 1313), (1313, 1381))
N = 1381


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value)


def gap(row):
    return row["raw"][0] - row["raw"][1]


def check_geometry(row, options):
    """Check consecutive launches of the dense projection, including both 512s."""
    # The 852-token server batch runs as 512 and 340. The few-column and
    # vector paths for 13, 4 and 1 tokens do not enter the traced MMQ kernel.
    cols = [512, 340, *BATCHES[row["policy"]][2:-1]]
    shapes = row["shapes"]
    require([x[0] for x in shapes] == cols, "MMQ launch order changed")
    for shape in shapes:
        require(
            len(shape) == 6 and all(type(x) is int and x > 0 for x in shape),
            "Malformed MMQ launch",
        )
        width, j, i, tiles, default, blocks = shape
        targeted = options.get("FLIP_COLUMNS", width) == width
        expected = {512: 128, 448: 112, 340: 128, 64: 64}[width]
        if targeted:
            expected = options.get("FLIP_WIDTH", expected)
        require(i == 128 and j == expected, "Wrong MMQ tile dimensions")
        require(tiles == (SHAPES[DEST] // i) * math.ceil(width / j), "Wrong tile count")
        # Default grid size is measured, not inferred from a GPU product name.
        override = targeted and options.get("FLIP_MMQ") in (WEIGHT, "dense", "all")
        require(blocks == (tiles if override else default), "Wrong reduction grid")


def validate_runs(config, rows):
    require(
        config["experiment"] == "mmq" and config["flags"] == FLAGS,
        "Unexpected MMQ configuration",
    )
    expected = json.loads((ROOT / "results/checkpoints/weights.json").read_text())
    require(config["weights"] == expected, "Wrong weights")
    for binary in (
        "llama-server",
        "libllama-server-impl.so",
        "libllama.so",
        "libggml-cpu.so",
        "libggml-cuda.so",
    ):
        require(valid_hash(config["hashes"].get(binary)), "Missing build digest")
    original = examples()[0]
    schedule = (
        (p, name, opts, on) for p, name, opts in conditions() for on in (False, True)
    )
    indexed = {}
    default_grids = {}
    for row, (p, name, opts, on) in zip(rows, schedule, strict=True):
        require(
            row["policy"] == p and row["name"] == name and row["capture"] is on,
            "Unexpected MMQ condition or capture order",
        )
        require(
            row["id"] == original["id"]
            and row["sha256"] == fingerprint(original["prompt"]),
            "Wrong MMQ prompt",
        )
        require(
            row["prompt_n"] == N
            and row["cache_n"] == 0
            and row["restored"] == row["created"] == row["top"] == [],
            "Unexpected state reuse, write, score request or input length",
        )
        cuts = BATCHES[p]
        require(
            row["batches"][: len(cuts)] == cuts
            and all(n == 1 for n in row["batches"][len(cuts) :]),
            "Wrong server splits",
        )
        require(
            len(row["raw"]) == 2
            and all(math.isfinite(x) for x in row["raw"])
            and math.isfinite(row["seconds"])
            and row["seconds"] > 0,
            "Invalid logit or elapsed time",
        )
        require(
            row["finish"] in ("stop", "length") and row["answer"].strip(),
            "Missing completion",
        )
        require(
            not row["hashes"]
            if not on
            else DEST in row["hashes"]
            and row["hashes"].keys() <= SHAPES.keys()
            and all(valid_hash(h) for h in row["hashes"].values()),
            "Missing or unexpected capture hash",
        )
        check_geometry(row, opts)
        for _, _, _, tiles, default, _ in row["shapes"]:
            require(
                default_grids.setdefault(tiles, default) == default,
                "Inconsistent default block count",
            )
        if on:
            require(
                row["shapes"] == indexed[p, name, False]["shapes"],
                "Capture changed MMQ geometry",
            )
        indexed[p, name, on] = row
    return indexed


def tensor_bytes(path, row):
    """Read one bounded prompt prefix. Never include later generated tokens."""
    directory = path / f"{row['policy']}-{row['name']}-1"
    buffers = {}
    for tensor, width in SHAPES.items():
        file = directory / (tensor + ".bin")
        require(
            file.is_file() == (tensor in row["hashes"]), "Capture file list mismatch"
        )
        if tensor not in row["hashes"]:
            continue
        stride = 4 * width
        require(
            file.stat().st_size == sum(row["batches"]) * stride,
            f"Unexpected byte count for {file}",
        )
        with file.open("rb") as stream:
            buf = stream.read(N * stride)
        require(
            len(buf) == N * stride and sha(buf) == row["hashes"][tensor],
            f"Prompt hash mismatch for {file}",
        )
        if tensor in (SOURCE, DEST):
            buffers[tensor] = buf
    return buffers


def hashes(buffers):
    return {
        key: [
            sha(memoryview(buf)[a * SHAPES[key] * 4 : b * SHAPES[key] * 4])
            for a, b in REGIONS
        ]
        for key, buf in buffers.items()
    }


def differences(left, right, width, start, end):
    """Count unequal float32 bit patterns, including signed-zero differences."""
    stride = width * 4
    windows = []
    changed = words = 0
    for t in range(start, end):
        a, b = t * stride, (t + 1) * stride
        x, y = left[a:b], right[a:b]
        if x == y:
            continue
        if windows and windows[-1][1] == t:
            windows[-1][1] += 1
        else:
            windows.append([t, t + 1])
        changed += 1
        words += sum(
            u != v
            for u, v in zip(
                memoryview(x).cast("I"), memoryview(y).cast("I"), strict=True
            )
        )
    return {"rows": changed, "words": words, "windows": windows}


def compare(left, right):
    return {
        tensor: [
            differences(left[tensor], right[tensor], SHAPES[tensor], a, b)
            for a, b in REGIONS
        ]
        for tensor in (SOURCE, DEST)
        if tensor in left and tensor in right
    }


def pairs():
    for name in NAMES:
        yield f"stock-{name}", f"extra-{name}"
        if name != "baseline":
            for policy in POLICIES:
                yield f"{policy}-baseline", f"{policy}-{name}"


def extract(path):
    config = json.loads((path / "config.json").read_text())
    rows = [json.loads(line) for line in (path / "rows.jsonl").read_text().splitlines()]
    indexed = validate_runs(config, rows)
    digests, comparisons, buffers = {}, {}, {}
    # Retain both baseline policies and only the current pair of interventions.
    for left, right in pairs():
        for key in (left, right):
            if key not in buffers:
                policy, name = key.split("-", 1)
                buffers[key] = tensor_bytes(path, indexed[policy, name, True])
                digests[key] = hashes(buffers[key])
        comparisons[left + "/" + right] = compare(buffers[left], buffers[right])
        if left.endswith("-baseline") and not right.endswith("-baseline"):
            del buffers[right]
    return {
        "config": config,
        "rows": rows,
        "region_hashes": digests,
        "comparisons": comparisons,
    }


def check_difference(diff, region, width, same):
    start, end = region
    previous = start - 1
    count = 0
    for a, b in diff["windows"]:
        require(
            type(a) is type(b) is int and previous < a < b <= end,
            "Bad or overlapping difference windows",
        )
        count += b - a
        previous = b
    require(
        diff["rows"] == count and (count == 0) == same,
        "Row count disagrees with windows or digest",
    )
    require(
        type(diff["words"]) is int and count <= diff["words"] <= count * width,
        "Bad changed element count",
    )


def validate(summary):
    indexed = validate_runs(summary["config"], summary["rows"])
    hashes_by_capture = summary["region_hashes"]
    require(
        set(hashes_by_capture) == {p + "-" + name for p in POLICIES for name in NAMES},
        "Wrong digest schedule",
    )
    for key, tensors in hashes_by_capture.items():
        policy, name = key.split("-", 1)
        captured = indexed[policy, name, True]["hashes"]
        require(
            set(tensors) == {SOURCE, DEST}.intersection(captured),
            "Missing tensor hashes",
        )
        for digests in tensors.values():
            require(
                len(digests) == len(REGIONS) and all(map(valid_hash, digests)),
                "Bad region hashes",
            )
    comparisons = summary["comparisons"]
    require(
        set(comparisons) == {a + "/" + b for a, b in pairs()},
        "Wrong comparison schedule",
    )
    for left, right in pairs():
        a, b = hashes_by_capture[left], hashes_by_capture[right]
        comparison = comparisons[left + "/" + right]
        require(set(comparison) == a.keys() & b.keys(), "Missing comparison")
        for key, diffs in comparison.items():
            for i, (region, diff) in enumerate(zip(REGIONS, diffs, strict=True)):
                check_difference(diff, region, SHAPES[key], a[key][i] == b[key][i])
    return indexed


def spans(windows):
    if not windows:
        return "—"
    text = ", ".join(f"[{a}, {b})" for a, b in windows[:4])
    return text if len(windows) <= 4 else f"{text} and {len(windows) - 4} more"


def crossover(j_stock, j_extra):
    """Intervals in the shared 448-token portion with different column tiles."""
    left, right = REGIONS[1]
    windows = []
    for changed, items in groupby(
        range(left, right), lambda i: (i - left) // j_stock != (i - left) // j_extra
    ):
        if changed:
            positions = list(items)
            windows.append([positions[0], positions[-1] + 1])
    return windows


def report(summary):
    rows = validate(summary)
    comparisons = summary["comparisons"]
    baseline = comparisons["stock-baseline/extra-baseline"]
    stock_j, extra_j = [rows[p, "baseline", True]["shapes"][2][1] for p in POLICIES]
    predicted = crossover(stock_j, extra_j)
    observed = baseline[DEST][1]
    match = "match" if predicted == observed["windows"] else "differ from"
    inputs = (
        f"{baseline[SOURCE][1]['rows']} input rows differed in that interval."
        if SOURCE in baseline
        else "The projection input was unavailable in this comparison."
    )
    lines = [
        "# Where do the layer 0 projection outputs first differ?",
        "",
        (
            "This probe replays one prompt asking for `item_59()`. Its correct answer is 100. "
            "Stock and extra process the same 1,381 tokens with checkpoint writes and reuse "
            "disabled. Stock processes 512 tokens starting at zero-based position 865. "
            "Extra processes 448, then 64. The common interval ends just before token 1,313."
        ),
        "",
        "## Baseline alignment",
        "",
        (
            f"The measured column tile widths J were {stock_j} for stock and {extra_j} for "
            f"extra. Within [865, 1313), different tile indices occur at {spans(predicted)}. "
            f"These intervals {match} the observed projection output windows "
            f"({observed['rows']} token rows, {observed['words']:,} differing float32 words). "
            + inputs
        ),
        "",
        (
            "The tile index is the local token offset divided by J, rounded down. "
            "This alignment check describes where a change could occur. It cannot by itself "
            "determine which operation changed the model’s answer."
        ),
        "",
        "## Launch geometry and answer checks",
        "",
        (
            "Each row covers two separate requests, first with activation capture off and "
            "then with capture on. Their traced launch shapes must agree. The table shows "
            "the launch starting at token 865 for `blk.0.ssm_out.weight` (4,096 inputs, "
            "2,048 outputs). I counts output rows per tile and J counts token columns. "
            "The grid column gives default → actual CUDA blocks. Gap is the pre-sampling "
            "logit for digit 1 minus that for digit 5."
        ),
        "",
        "| Policy | Probe | Columns | I × J | Tiles | Grid | Answer off / on | Gap off / on |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    same_answers = same_logits = 0
    for policy, name, _ in conditions():
        plain, captured = [rows[policy, name, on] for on in (False, True)]
        cols, j, i, tiles, default, blocks = plain["shapes"][2]
        same_answers += plain["answer"] == captured["answer"]
        same_logits += plain["raw"] == captured["raw"]
        lines.append(
            f"| {policy} | {name} | {cols} | {i} × {j} | {tiles} | {default} → {blocks} | "
            f"{plain['answer'].strip()} / {captured['answer'].strip()} | "
            f"{gap(plain):+.3f} / {gap(captured):+.3f} |"
        )
    total = len(rows) // 2
    lines.extend(
        [
            "",
            (
                f"Capture off and on agreed on {same_answers}/{total} answers and on both "
                f"recorded logits in {same_logits}/{total} pairs. A callback can change execution. "
                "Matching endpoints cannot validate unobserved intermediate values."
            ),
            "",
            (
                "Width probes request J = 112 or 128. One-tile probes assign one CUDA block "
                "per output tile, avoiding a split of the reduction across blocks. The combined "
                "probes do both. Width changes can also change the number of tiles and the "
                "default grid. Dense and all override the grid more broadly, for dense or all "
                "eligible quantized matrix multiplies respectively."
            ),
            "",
            "## Stock versus extra with the same intervention",
            "",
            (
                "Input is `final_output-0` after gated normalization. Output is `linear_attn_out-0` "
                "after projection. Each count is the number of token rows with any difference in "
                "the float32 bit patterns. Ranges include their start and exclude their end. "
                "A dash means no differing rows. An unavailable dump is marked n/a."
            ),
            "",
            "| Probe | Input [0, 865) | Output [0, 865) | Input [865, 1313) | Output [865, 1313) | Output windows in [865, 1313) |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )

    def add_row(label, diff):
        counts = [
            str(diff[key][i]["rows"]) if key in diff else "n/a"
            for i in (0, 1)
            for key in (SOURCE, DEST)
        ]
        cells = [label, *counts, spans(diff[DEST][1]["windows"])]
        lines.append("| " + " | ".join(cells) + " |")

    for name in NAMES:
        add_row(name, comparisons[f"stock-{name}/extra-{name}"])
    lines.extend(
        [
            "",
            "## Each intervention versus its own baseline",
            "",
            (
                "The server’s 852-token batch splits into 512 and 340. A stock intervention "
                "filtered to 512 columns also reaches the earlier launch at [13, 525). "
                "The corresponding extra filter targets only the 448-column launch. The "
                "pre-865 columns check for changes before the main comparison."
            ),
            "",
            "| Policy and probe | Input [0, 865) | Output [0, 865) | Input [865, 1313) | Output [865, 1313) | Output windows in [865, 1313) |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for policy in POLICIES:
        for name in NAMES[1:]:
            add_row(
                f"{policy} {name}", comparisons[f"{policy}-baseline/{policy}-{name}"]
            )
    lines.extend(
        [
            "",
            "## Evidence boundary",
            "",
            (
                "This is a diagnostic on a selected prompt and one CUDA build. If inputs differ, "
                "an output difference can originate upstream. Even equal projection inputs and "
                "a changed output cannot establish that this layer caused a later answer change. "
                "The broad interventions can affect many other layers."
            ),
            "",
            (
                "The [summary](../results/flip/mmq/summary.json) preserves request records, "
                "SHA-256 digests, counts and all difference windows, including [1313, 1381). "
                "Generated tokens are excluded. Offline verification checks the schedule, "
                "launch geometry and consistency of the saved statistics. Recomputing the "
                "differences requires the local activation dumps."
            ),
            "",
            (
                "[Collector](../flip_mmq.py) · [Probe patch](../patches/mmq-probe.patch) · "
                "[Extractor](../flip_mmq_report.py)"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extract", type=Path, metavar="RUN_DIR")
    mode.add_argument("--check", action="store_true")
    parser.add_argument(
        "--output", type=Path, help="Local directory for summary.json and report.md"
    )
    args = parser.parse_args()
    summary_file = args.output / "summary.json" if args.output else SUMMARY
    report_file = args.output / "report.md" if args.output else REPORT
    if args.extract:
        summary = extract(args.extract)
    else:
        summary = json.loads(summary_file.read_text())
    text = report(summary)
    if args.output:
        text = text.replace("../results/flip/mmq/summary.json", "summary.json").split(
            "\n[Collector]"
        )[0]
    if args.check:
        require(report_file.read_text(encoding="utf-8") == text, "Stale MMQ report")
        return
    if args.extract:
        if args.output:
            args.output.mkdir(parents=True, exist_ok=False)
        else:
            summary_file.parent.mkdir(parents=True, exist_ok=True)
        summary_file.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    report_file.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
