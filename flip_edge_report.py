"""Extract the one-coordinate intervention or verify its compact report offline."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

from checkpoint_bench import ROOT
from flip_bench import fingerprint
from flip_inputs import examples
from flip_layers import BATCHES, LAYERS, SHAPE, N, dimensions, first, routing
from report import require

DEFAULT = ROOT / "results/flip/edge"
DOC = ROOT / "docs/flip-edge.md"
DELTAS = [0, 2, 1, -1, -2, 4, -4, 8, -8, 0, 2]
KEY = "linear_attn_out-0"
INDEX = 13 * 2048 + 7


def tensor(np, path, key):
    width = math.prod(dimensions(key))
    arrays = [
        np.memmap(path / side / (key + ".bin"), mode="r", dtype="<f4", shape=(N, width))
        for side in ("0", "2")
    ]
    diff = np.subtract(*arrays, dtype=np.float64)
    require(np.isfinite(diff).all(), "Invalid activation")
    changed = (diff != 0).any(axis=1)
    data = {
        "first": first(np, changed),
        "rows": int(changed.sum()),
        "count": int(np.count_nonzero(diff)),
        "peak": float(np.max(np.abs(diff))),
        "hashes": [hashlib.sha256(a).hexdigest() for a in arrays],
    }
    np.square(diff, out=diff)
    data.update(
        rms=math.sqrt(float(diff.mean())), last=math.sqrt(float(diff[-1].mean()))
    )
    if key.startswith("ffn_moe_logits"):
        route = routing(np, arrays)
        data["route"] = {k: route[k] for k in ("changed", "excluded", "first", "last")}
        if route["changed"]:
            data["ids"] = [
                np.argsort(-a[route["first"]], kind="stable")[:8].tolist()
                for a in arrays
            ]
    return data


def extract(path):
    import numpy as np

    config = json.loads((path / "config.json").read_text())
    require(config["experiment"] == "edge", "Wrong experiment")
    rows = [json.loads(s) for s in (path / "rows.jsonl").read_text().splitlines()]
    require([r["delta"] for r in rows] == DELTAS, "Incomplete sweep")
    base = (path / "0" / (KEY + ".bin")).read_bytes()
    require(len(base) == N * 2048 * 4, "Incorrect baseline size")
    bits = struct.unpack_from("<I", base, INDEX * 4)[0]
    for i, row in enumerate(rows):
        name = ("" if i < 2 else "repeat-") + str(row["delta"])
        if i < 2:
            shapes = {}
            for line in (path / (name + ".log")).read_text().splitlines():
                match = SHAPE.fullmatch(line)
                if match:
                    shapes.setdefault(match[1], []).append(
                        tuple(map(int, match.groups()[1:]))
                    )
            for key in [KEY] + [
                f"{k}-{j}" for j in LAYERS for k in ("l_last", "ffn_moe_logits")
            ]:
                dims = dimensions(key)
                width = math.prod(dims)
                expected_shapes = [
                    (*dims, n, *([1] * (3 - len(dims))), 4 * n * width)
                    for n in (13, 512, 340, 512, 4)
                ]
                require(
                    shapes.get(key) == expected_shapes
                    and (path / name / (key + ".bin")).stat().st_size == 4 * N * width,
                    f"Bad layout {key}",
                )
        require((path / name / (KEY + ".bin")).read_bytes() == base, "Preimage changed")
        expected = bytearray(base)
        struct.pack_into("<I", expected, 4 * INDEX, bits + row["delta"])
        require(
            (path / name / (KEY + ".replace")).read_bytes() == expected,
            "Unexpected edit",
        )
        row["replacement"] = hashlib.sha256(expected).hexdigest()
        row.pop("seconds")
    layers = [
        {key: tensor(np, path, f"{key}-{i}") for key in ("l_last", "ffn_moe_logits")}
        for i in LAYERS
    ]
    return {
        "config": config,
        "numpy": np.__version__,
        "bits": bits,
        "rows": rows,
        "layers": layers,
    }


def value(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def render(data, *, local=False):
    rows = data["rows"]
    layers = data["layers"]
    bits = data["bits"]
    require(
        data["config"]["experiment"] == "edge" and len(layers) == len(LAYERS),
        "Invalid capture",
    )
    require(
        [r["delta"] for r in rows] == DELTAS and rows[:2] == rows[-2:],
        "Schedule or repeat mismatch",
    )
    require(1 < value(bits - 8) < value(bits + 8) < 2, "Unexpected float range")
    prompt = fingerprint(examples()[0]["prompt"])
    for r in rows:
        require(
            r["sha256"] == prompt
            and r["id"] == "original"
            and r["prompt_n"] == N
            and r["cache_n"] == 0
            and r["restored"] == r["created"] == []
            and r["batches"] == BATCHES["stock"]
            and r["finish"] == "length",
            "Invalid request",
        )
        one, five = r["raw"]
        lp = {t["token"]: t["logprob"] for t in r["top"]}
        require(
            r["answer"] == r["top"][0]["token"] == ("1" if one > five else "5")
            and math.isclose(one - five, lp["1"] - lp["5"], abs_tol=1e-5),
            "Inconsistent scores",
        )
    require([r["answer"] for r in rows[:2]] == ["5", "1"], "Decision did not flip")
    for layer in layers:
        for key, d in layer.items():
            require(
                0 <= d["rows"] <= N
                and d["rows"]
                <= d["count"]
                <= d["rows"] * math.prod(dimensions(key + "-0"))
                and (
                    (d["first"] is None)
                    if not d["rows"]
                    else 13 <= d["first"] <= N - d["rows"]
                )
                and 0 <= d["rms"] <= d["peak"] < math.inf
                and 0 <= d["last"] <= d["peak"]
                and (d["count"] > 0) == (d["rms"] > 0),
                "Invalid difference statistics",
            )
        logits = layer["ffn_moe_logits"]
        route = logits["route"]
        require(
            0 <= route["excluded"] <= N
            and 0 <= route["changed"] <= min(N - route["excluded"], logits["rows"]),
            "Invalid routing count",
        )
        if route["changed"]:
            a, b = map(set, logits["ids"])
            require(
                len(a) == len(b) == 8
                and a != b
                and (a | b) <= set(range(256))
                and logits["first"] <= route["first"] <= N - route["changed"],
                "Invalid router change",
            )
        else:
            require(
                route["first"] is None and not route["last"],
                "Unexpected router difference",
            )
    by_delta = {r["delta"]: r for r in rows}
    require(
        by_delta[1]["raw"] == by_delta[2]["raw"]
        and by_delta[-1]["answer"] == "1"
        and by_delta[8]["answer"] == "5",
        "Unexpected local response",
    )
    start = layers[0]["l_last"]
    idx = next(
        i for i, l in enumerate(layers) if l["ffn_moe_logits"]["route"]["changed"]
    )
    router = layers[idx]["ffn_moe_logits"]
    a, b = map(set, router["ids"])
    lines = [
        f"""# One float changes the first digit

On the selected stock prompt, changing only `{KEY}` at position 13, channel 7
(flat offset {INDEX}, all indices zero-based) from {value(bits):.10g} to
{value(bits + 2):.10g} changed the greedy first digit from **5 to 1**.
These float32 values differ by two representable steps ({value(bits + 2) - value(bits):.4g}).
This coordinate was selected by searching a projection difference. The intervention
shows sufficiency in this run. It cannot estimate prevalence or establish which
complete answer would be generated.

## Local sweep

Each row used a fresh process, the same 1,381 prompt tokens, zero cache reuse
and one generated token. The offset is in float32 steps from the original.
The first two runs captured all layers. The final two repeated those offsets
with selective capture and matched the recorded logits exactly.
Both immediate neighbors (−1 and +1) produced 1. The +1 and +2 runs matched
on both recorded logits. At +8 the digit returned to 5, so the response is
nonmonotonic. Only offsets 0 and +2 were replicated.

| Offset | Digit | Logit 1 minus logit 5 |
|---:|---:|---:|"""
    ]
    for r in rows:
        lines.append(
            f"| {r['delta']:+d} | {r['answer']} | {r['raw'][0] - r['raw'][1]:+.6f} |"
        )
    lines.append(f"""
## How the difference spreads

Layer 0 ends with {start["count"]} changed float at position {start["first"]}
(absolute difference {start["peak"]:.4g}). The first inferred top-eight set changes
occur at layer {idx} on {router["route"]["changed"]} positions. At the earliest
one, position {router["route"]["first"]}, the set loses {sorted(a - b)} and gains {sorted(b - a)}.
A targeted follow-up could swap those two router scores on the +2 run at that
position, preserving the score distribution while exchanging expert identities.

Rows count prompt positions with any unequal float. RMS values use all 8,192
`l_last` elements per position, aggregated across the prompt or restricted to
its last position. Router rows compare 256 `ffn_moe_logits` scores per position.
Sets ignore order and exclude exact eighth/ninth ties on either side. These
are inferences from raw scores. Actual dispatch, routing weights and a causal
role for any particular expert remain unverified. Only exact tensor names
are compared. Layer 39 is omitted because its output is cropped.

| Layer | Output rows | Output RMS | Last RMS | Router rows | Changed sets | First set change | Excluded ties |
|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for i, l in enumerate(layers):
        d = l["l_last"]
        f = l["ffn_moe_logits"]
        t = f["route"]
        lines.append(
            f"| {i} | {d['rows']} | {d['rms']:.3g} | {d['last']:.3g} | {f['rows']} | {t['changed']} | {t['first'] if t['changed'] else '—'} | {t['excluded']} |"
        )
    summary_link = "summary.json" if local else "../results/flip/edge/summary.json"
    check = " --output runs/edge-summary" if local else ""
    lines.append(f"""
## Reproduction

With NumPy and local captures, run
`python3 flip_edge_report.py --extract runs/edge --output runs/edge-summary`.
Use a fresh directory for `summary.json` and `report.md`. Extraction checks every
preimage, replacement and aligned tensor layout.
`python3 flip_edge_report.py --check{check}` uses the [saved summary]({summary_link})
and standard library to validate the sweep and regenerate the text in memory.
Recomputing tensor differences requires the original dumps.""")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path)
    parser.add_argument(
        "--output", type=Path, help="Local directory for summary.json and report.md"
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.output and not (args.extract or args.check):
        parser.error("--output requires --extract or --check")
    if args.output and not args.check and args.output.exists():
        parser.error("--output must be a fresh directory")
    path = (args.output or DEFAULT) / "summary.json"
    doc = args.output / "report.md" if args.output else DOC
    data = extract(args.extract) if args.extract else json.loads(path.read_text())
    text = render(data, local=args.output is not None)
    if args.check:
        require(
            json.loads(path.read_text()) == data and doc.read_text() == text,
            "Stale edge report",
        )
        return
    if args.extract:
        saved = json.dumps(data, indent=2, allow_nan=False) + "\n"
        path.parent.mkdir(parents=True, exist_ok=args.output is None)
        path.write_text(saved)
    doc.write_text(text)


if __name__ == "__main__":
    main()
