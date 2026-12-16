"""Compare aligned prompt activations. Only live extraction imports NumPy."""

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from checkpoint_bench import ROOT
from flip_bench import fingerprint
from flip_inputs import examples
from report import require

SUMMARY = ROOT / "results/flip/layers/summary.json"
REPORT = ROOT / "docs/flip-layers.md"
CONTROLS = ROOT / "results/flip/controls"
N = 1381
LAYERS = range(39)
POLICIES = ("stock", "extra")
BATCHES = {"stock": [13, 852, 512, 4], "extra": [13, 852, 448, 64, 4]}
ATTENTION = (
    "attn_output-0",
    "linear_attn_out-0",
    "attn_output-1",
    "linear_attn_out-1",
    "attn_output-2",
    "linear_attn_out-2",
    "attn_output-3",
    "attn_output-19",
    "attn_output-35",
    "linear_attn_out-38",
)
TENSORS = [
    f"{name}-{i}" for i in LAYERS for name in ("l_last", "ffn_moe_logits")
] + list(ATTENTION)
SHAPE = re.compile(r"flip tensor (\S+) (\d+) (\d+) (\d+) (\d+) (\d+)")


def dimensions(key):
    name, number = key.split("-")
    if name == "l_last":
        return (2048, 4)
    if name == "ffn_moe_logits":
        return (256,)
    if name == "attn_output" and int(number) % 4 != 3:
        return (128, 32)
    return (2048,)


def check_shapes(path, policy, row):
    """Check actual microbatch boundaries and full files before taking the prompt prefix."""
    chunks = defaultdict(list)
    for line in (path / f"{policy}.log").read_text().splitlines():
        match = SHAPE.fullmatch(line)
        if match:
            chunks[match[1]].append(tuple(map(int, match.groups()[1:])))
    batches = row["batches"]
    cuts = BATCHES[policy]
    require(
        batches[: len(cuts)] == cuts and sum(cuts) == N, "Unexpected batch boundaries"
    )
    generated = batches[len(cuts) :]
    require(all(n == 1 for n in generated), "Invalid generation batches")
    sizes = [13, 512, 340, *cuts[2:], *generated]
    for key in TENSORS:
        dims = dimensions(key)
        width = math.prod(dims)
        expected = [(*dims, n, *([1] * (3 - len(dims))), 4 * width * n) for n in sizes]
        require(chunks[key] == expected, f"Unexpected tensor layout for {policy}/{key}")
        require(
            (path / policy / (key + ".bin")).stat().st_size == sum(sizes) * width * 4,
            f"Unexpected byte count for {policy}/{key}",
        )


def first(np, mask):
    nonzero = np.flatnonzero(mask)
    return int(nonzero[0]) if nonzero.size else None


def routing(np, arrays):
    """Omit rows tied across the eighth/ninth boundary from set comparisons."""
    ids, tied = [], []
    for values in arrays:
        rank = np.argsort(-values, axis=1, kind="stable")[:, :9]
        scores = np.take_along_axis(values, rank[:, 7:9], axis=1)
        tied.append(scores[:, 0] == scores[:, 1])
        ids.append(np.sort(rank[:, :8], axis=1))
    ambiguous = tied[0] | tied[1]
    changed = (ids[0] != ids[1]).any(axis=1) & ~ambiguous
    return {
        "stock_ties": int(tied[0].sum()),
        "extra_ties": int(tied[1].sum()),
        "excluded": int(ambiguous.sum()),
        "changed": int(changed.sum()),
        "first": first(np, changed),
        "last": None if ambiguous[-1] else bool(changed[-1]),
    }


def compare(np, path, key):
    width = math.prod(dimensions(key))
    arrays = [
        np.memmap(path / p / (key + ".bin"), dtype="<f4", mode="r", shape=(N, width))
        for p in POLICIES
    ]
    delta = np.subtract(*arrays, dtype=np.float64)
    require(np.isfinite(delta).all(), f"Nonfinite activation in {key}")
    different = (delta != 0).any(axis=1)
    np.square(delta, out=delta)
    result = {
        "sha256": {
            p: hashlib.sha256(a).hexdigest()
            for p, a in zip(POLICIES, arrays, strict=True)
        },
        "first": first(np, different),
        "changed": int(different.sum()),
        "rms": math.sqrt(float(delta.mean())),
        "last_rms": math.sqrt(float(delta[-1].mean())),
    }
    if key.startswith("ffn_moe_logits-"):
        result["top8"] = routing(np, arrays)
    return result


def extract(path):
    import numpy as np

    config = json.loads((path / "config.json").read_text())
    require(config.pop("experiment") == "capture", "Wrong experiment")
    expected = json.loads((CONTROLS / "config.json").read_text())
    expected.pop("experiment")
    require(config == expected, "Capture and no-write controls used different settings")
    rows = [json.loads(line) for line in (path / "rows.jsonl").read_text().splitlines()]
    require(
        [r["policy"] for r in rows] == list(POLICIES), "Unexpected capture schedule"
    )
    for r in rows:
        check_shapes(path, r["policy"], r)
    return {
        "tokens": N,
        "numpy": np.__version__,
        "endpoints": {
            r["policy"]: {
                k: r[k]
                for k in (
                    "sha256",
                    "answer",
                    "finish",
                    "raw",
                    "prompt_n",
                    "cache_n",
                    "restored",
                    "created",
                    "batches",
                )
            }
            for r in rows
        },
        "tensors": {key: compare(np, path, key) for key in TENSORS},
    }


def validate(summary):
    require(summary["tokens"] == N, "Unexpected prompt length")
    prompt_hash = fingerprint(examples()[0]["prompt"])
    refs = [
        json.loads(line) for line in (CONTROLS / "rows.jsonl").read_text().splitlines()
    ]
    for policy in POLICIES:
        row = summary["endpoints"][policy]
        (ref,) = [
            r
            for r in refs
            if r["condition"] == "no-write" and r["policy"] == policy and r["scores"]
        ]
        require(
            row == {k: ref[k] for k in row}, "Endpoint differs from no-write control"
        )
        require(
            row["sha256"] == prompt_hash
            and row["prompt_n"] == N
            and row["cache_n"] == 0
            and row["created"] == row["restored"] == []
            and row["finish"] == "stop",
            "Wrong prompt, reuse, or checkpoint writes",
        )
        require(
            row["batches"][: len(BATCHES[policy])] == BATCHES[policy],
            "Batch schedule drift",
        )
    tensors = summary["tensors"]
    require(set(tensors) == set(TENSORS), "Wrong tensor list")
    for key, r in tensors.items():
        require(
            set(r["sha256"]) == set(POLICIES)
            and all(re.fullmatch("[0-9a-f]{64}", h) for h in r["sha256"].values()),
            "Bad activation hash",
        )
        require(
            all(math.isfinite(r[k]) and r[k] >= 0 for k in ("rms", "last_rms")),
            "Invalid RMS",
        )
        require(
            (r["first"] is None and r["changed"] == 0 and r["rms"] == 0)
            or (
                type(r["first"]) is int
                and 0 <= r["first"] < N
                and 0 < r["changed"] <= N - r["first"]
                and r["rms"] > 0
            ),
            "Inconsistent change count",
        )
        require(
            r["last_rms"] <= r["rms"] * math.sqrt(N) + 1e-12, "Invalid final-token RMS"
        )
        if key.startswith("ffn_moe_logits-"):
            t = r["top8"]
            a, b = t["stock_ties"], t["extra_ties"]
            require(
                0 <= min(a, b) and max(a, b) <= t["excluded"] <= min(N, a + b),
                "Bad tie counts",
            )
            require(
                0 <= t["changed"] <= min(r["changed"], N - t["excluded"]),
                "Bad set count",
            )
            require(
                (t["first"] is None and t["changed"] == 0)
                or (t["changed"] > 0 and r["first"] <= t["first"] <= N - t["changed"]),
                "Bad first set change",
            )
            require(
                (t["last"] is None and t["excluded"] > 0)
                or t["last"] is False
                or (t["last"] is True and t["changed"] > 0 and r["last_rms"] > 0),
                "Bad final set",
            )


def show(index):
    return "—" if index is None else str(index)


def report(summary):
    validate(summary)
    tensors = summary["tensors"]
    endpoints = summary["endpoints"]
    routes = [tensors[f"ffn_moe_logits-{i}"]["top8"] for i in LAYERS]
    flips = sum(t["changed"] for t in routes)
    ties = sum(t["excluded"] for t in routes)
    start = next((i for i, t in enumerate(routes) if t["changed"]), None)
    lines = [
        "# Where do the two prefill schedules diverge?",
        "",
        (
            "One fresh request asks for the return value of item_59. Both runs process the same "
            "1,381 tokens with checkpoint writes and prompt reuse disabled. Stock processes a "
            "512-token segment in one pass. Extra divides it into 448 and 64. Both process the "
            "same final four tokens together. [Protocol](flip-protocol.md) · [Summary](../results/flip/layers/summary.json)"
        ),
        "",
        "| Schedule | Answer | First logit for 1 | First logit for 5 | Difference (1 − 5) |",
        "|---|---:|---:|---:|---:|",
    ]
    for p, r in endpoints.items():
        one, five = r["raw"]
        lines.append(
            f"| {p} | {r['answer']} | {one:.5f} | {five:.5f} | {one - five:+.5f} |"
        )
    lines.extend(
        [
            "",
            (
                "The answers and both logged scores match the [no-write controls](flip-controls.md) "
                "without the capture callback at recorded precision. Recording intermediate tensors "
                "can still affect execution. These comparisons locate differences in this one example "
                "and cannot identify the kernel or operation that caused the answer to change."
            ),
            "",
            "## Layer outputs and router scores",
            "",
            (
                "Layers and token positions start at zero. The first 865 tokens have identical batch "
                "boundaries. Stock and extra then use different batch shapes from index 865, even "
                "before the extra boundary at 1,313. A change there does not imply attention to future tokens."
            ),
            "",
            (
                "First is the earliest prompt position with any unequal float32 component. Changed "
                "counts such positions. RMS is the root mean square difference across all prompt "
                "positions and components, calculated in float64. Last RMS uses only position 1,380, "
                "which predicts the first answer token. Layer outputs have 8,192 components and "
                "router scores have 256. Their scales differ. A dash means no observed difference."
            ),
            "",
            "| Layer | Output first | Changed | RMS | Last RMS | Router first | Changed | RMS | Last RMS |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for i in LAYERS:
        cells = [str(i)]
        for name in ("l_last", "ffn_moe_logits"):
            r = tensors[f"{name}-{i}"]
            cells.extend(
                [
                    show(r["first"]),
                    str(r["changed"]),
                    f"{r['rms']:.4g}",
                    f"{r['last_rms']:.4g}",
                ]
            )
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## Estimated expert sets",
            "",
            (
                f"Ranking the 256 raw router logits gives different top-eight sets at **{flips:,} of "
                f"{N * len(LAYERS) - ties:,}** comparable layer and token pairs. The first layer with a "
                f"different set is {show(start)}. These pairs come from one prompt and share context."
            ),
            "",
            (
                "A tie means equal scores in eighth and ninth place. Excluded counts positions tied "
                "in either run, once per layer. Changed ignores expert order and excludes these "
                "positions. Last compares the final prompt position. The rankings are proxies for "
                "routing. The callback did not record dispatched expert IDs, and softmax rounding or "
                "tie handling could change the selected set."
            ),
            "",
            "| Layer | Stock ties | Extra ties | Excluded | Changed | First change | Last changed |",
            "|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for i, t in enumerate(routes):
        last = "tie" if t["last"] is None else ("yes" if t["last"] else "no")
        lines.append(
            f"| {i} | {t['stock_ties']} | {t['extra_ties']} | {t['excluded']} | "
            f"{t['changed']} | {show(t['first'])} | {last} |"
        )
    lines.extend(
        [
            "",
            "## Selected attention tensors",
            "",
            (
                "For recurrent layers, attn_output precedes gated normalization and the output "
                "projection. linear_attn_out follows that projection. On layers 3, 19 and 35, "
                "attn_output is the projected output of indexed attention."
            ),
            "",
            "| Tensor | Width | First | Changed | RMS | Last RMS |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for key in ATTENTION:
        r = tensors[key]
        lines.append(
            f"| `{key}` | {math.prod(dimensions(key))} | {show(r['first'])} | "
            f"{r['changed']} | {r['rms']:.4g} | {r['last_rms']:.4g} |"
        )
    lines.extend(
        [
            "",
            "## Reproduction and limits",
            "",
            (
                "The extractor checks each logged tensor shape and byte count, reads only exact "
                "tensor names, ignores reshaped aliases and hashes the first 1,381 rows of each "
                "little-endian float32 dump. All later rows belong to generation and are excluded. "
                "Layer 39 is omitted because its output and router tensors are cropped to requested "
                "output positions and lack a complete prompt."
            ),
            "",
            (
                "After collecting local dumps with `flip_capture.py`, regenerate the summary and report "
                f"using NumPy (run version {summary['numpy']}). The offline check uses the Python standard "
                "library to validate the archived summary, compare endpoints to the controls and "
                "rebuild the tables. Recomputing tensor statistics requires the local dumps."
            ),
            "",
            "```bash",
            "python3 flip_layers.py --extract runs/capture --controls runs/controls --output runs/layers",
            "python3 flip_layers.py --check",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--extract", type=Path, metavar="CAPTURE_DIR")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--controls", type=Path)
    args = parser.parse_args()
    if args.controls:
        if not args.output:
            parser.error("--controls requires --output")
        CONTROLS = args.controls
    if args.output:
        if not args.extract:
            parser.error("--output requires --extract")
        args.output.mkdir(parents=True, exist_ok=False)
        SUMMARY = args.output / "summary.json"
        REPORT = args.output / "report.md"
    summary = extract(args.extract) if args.extract else json.loads(SUMMARY.read_text())
    rendered = report(summary)
    if args.check:
        require(rendered == REPORT.read_text(), "Layer report is stale")
    else:
        if args.extract:
            SUMMARY.parent.mkdir(parents=True, exist_ok=True)
            SUMMARY.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        REPORT.write_text(rendered)
