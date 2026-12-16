"""Check the layer-two router experiment against the two captured backgrounds."""

import argparse
import hashlib
import heapq
import json
import math
import re
import struct
from pathlib import Path

from checkpoint_bench import ROOT
from report import require

ARCHIVE = ROOT / "results/flip/router"
EDGE = ROOT / "results/flip/edge/summary.json"
REPORT = ROOT / "docs/flip-router.md"


def finite(values):
    return (
        isinstance(values, list)
        and len(values) == 2
        and all(type(v) in (float, int) and math.isfinite(v) for v in values)
    )


def validate_routes(routes, layer):
    positions = [r["pos"] for r in routes]
    require(
        all(type(p) is int and 13 <= p < 1381 for p in positions)
        and positions == sorted(set(positions))
        and len(positions) == layer["route"]["changed"] == 20
        and positions[0] == layer["route"]["first"]
        and layer["route"]["excluded"] == 0,
        "Unexpected router positions",
    )
    a, b = map(set, layer["ids"])
    require(
        a - b == {routes[0]["base"]} and b - a == {routes[0]["donor"]},
        "Wrong first pair",
    )
    for r in routes:
        i, j = r["base"], r["donor"]
        require(
            all(type(x) is int and 0 <= x < 256 for x in (i, j)) and i != j,
            "Invalid expert IDs",
        )
        values = r["values"]
        require(
            len(values) == 2
            and all(finite(pair) for pair in values)
            and values[0][0] > values[0][1]
            and values[1][0] < values[1][1],
            "Expert ranks do not reverse",
        )
    return positions


def verify_dumps(path, routes, layer):
    """Optionally reconstruct the manifest independently using the raw captures."""
    members = []
    for i, d in enumerate((0, 2)):
        raw = (path / str(d) / "ffn_moe_logits-2.bin").read_bytes()
        require(
            len(raw) == 1381 * 256 * 4
            and hashlib.sha256(raw).hexdigest() == layer["hashes"][i],
            "Router capture mismatch",
        )
        rows = list(struct.iter_unpack("<256f", raw))
        ids = []
        for values in rows:
            rank = heapq.nlargest(9, range(256), key=values.__getitem__)
            require(values[rank[7]] > values[rank[8]], "Ambiguous top eight")
            ids.append(set(rank[:8]))
        members.append(ids)
        for r in routes:
            values = rows[r["pos"]]
            require(
                [values[r["base"]], values[r["donor"]]] == r["values"][i],
                "Recorded score mismatch",
            )
    changed = {
        p: (a - b, b - a)
        for p, (a, b) in enumerate(zip(*members, strict=True))
        if a != b
    }
    require(
        changed == {r["pos"]: ({r["base"]}, {r["donor"]}) for r in routes},
        "Wrong expert differences",
    )


def gap(row):
    return row["raw"][0] - row["raw"][1]


def validate_rows(rows, positions, controls):
    order = [[], *[[p] for p in positions], positions]
    require(len(rows) == 2 * len(order), "Incomplete swap schedule")
    groups = []
    for start, control in zip((0, len(order)), controls, strict=True):
        group = rows[start : start + len(order)]
        require(
            group[0]["raw"] == control["raw"]
            and group[0]["answer"] == control["answer"],
            "Unmodified scores differ from capture",
        )
        for row, expected in zip(group, order, strict=True):
            require(
                row["positions"] == expected
                and all(type(p) is int for p in row["positions"])
                and type(row["delta"]) is int
                and row["delta"] == control["delta"],
                "Unexpected swap order",
            )
            require(
                all(
                    row[key] == control[key]
                    for key in (
                        "id",
                        "sha256",
                        "prompt_n",
                        "cache_n",
                        "restored",
                        "created",
                        "finish",
                        "batches",
                    )
                )
                and row["cache_n"] == 0
                and row["created"] == row["restored"] == [],
                "Unexpected prompt or reuse",
            )
            require(
                finite(row["raw"])
                and gap(row) != 0
                and row["answer"] == ("1" if gap(row) > 0 else "5"),
                "Invalid greedy digit",
            )
            top = row["top"]
            require(
                isinstance(top, list)
                and len(top) == 10
                and all(
                    isinstance(t, dict)
                    and isinstance(t.get("token"), str)
                    and type(t.get("logprob")) in (float, int)
                    and math.isfinite(t["logprob"])
                    and t["logprob"] <= 0
                    for t in top
                ),
                "Bad probability list",
            )
            scores = {t["token"]: t["logprob"] for t in top}
            require(
                top[0]["token"] == row["answer"]
                and {"1", "5"} <= scores.keys()
                and math.isclose(scores["1"] - scores["5"], gap(row), abs_tol=1e-5),
                "Probabilities disagree with logits",
            )
        groups.append(group)
    return groups


def validate_config(config, expected, allow_rebuild):
    expected = {**expected, "experiment": "router"}
    if allow_rebuild:
        hashes = config.get("hashes", {})
        require(
            hashes.keys() == expected["hashes"].keys()
            and all(
                isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v)
                for v in hashes.values()
            ),
            "Invalid build hashes",
        )
        expected["hashes"] = hashes
    require(config == expected, "Router settings differ from capture")


def summarize(path=ARCHIVE, dumps=None, edge_path=EDGE):
    edge = json.loads(edge_path.read_text())
    config = json.loads((path / "config.json").read_text())
    validate_config(
        config,
        edge["config"],
        path.resolve() != ARCHIVE.resolve() and edge_path.resolve() == EDGE.resolve(),
    )
    routes = json.loads((path / "routes.json").read_text())
    positions = validate_routes(routes, edge["layers"][2]["ffn_moe_logits"])
    rows = [json.loads(line) for line in (path / "rows.jsonl").read_text().splitlines()]
    if dumps is not None:
        verify_dumps(dumps, routes, edge["layers"][2]["ffn_moe_logits"])
    groups = validate_rows(rows, positions, edge["rows"][:2])
    lines = [
        """# Exchanging router scores at layer 2

The [one-float experiment](flip-edge.md) identified 20 positions where the two
backgrounds differ by one expert in their inferred top eight. On each background
we exchanged the two corresponding raw scores at one position at a time, then
at all 20 together. The backgrounds differ at position 13, channel 7 of
`linear_attn_out-0` by two float32 steps. All positions and IDs are zero-based.
"""
    ]
    for name, g in zip(("Original", "+2 steps"), groups, strict=True):
        flipped = sum(r["answer"] != g[0]["answer"] for r in g[1:-1])
        lines.append(
            f"- **{name}** started at {g[0]['answer']}. {flipped}/20 individual swaps changed the digit. Swapping all pairs together produced {g[-1]['answer']} (gap {gap(g[-1]):+.4f})."
        )
    both = sum(
        all(g[i]["answer"] != g[0]["answer"] for g in groups)
        for i in range(1, len(positions) + 1)
    )
    lines.append(
        f"- **{both}/20** individual pairs changed the digit on both backgrounds."
    )
    lines.append(f"""
At the earliest changed position ({positions[0]}), exchanging experts
{routes[0]["base"]} and {routes[0]["donor"]} moved the original gap from
{gap(groups[0][0]):+.4f} to {gap(groups[0][1]):+.4f}. On the +2 background
the reverse exchange moved it from {gap(groups[1][0]):+.4f} to {gap(groups[1][1]):+.4f}.

The gap is the first-token logit for 1 minus that for 5. Each change is relative
to the unswapped row on the same background. Expert IDs list the original
member first and the +2 member second. Both directions exchange the same IDs.

| Position | Expert IDs | Original digit | Gap | Change | +2 digit | Gap | Change |
|---|---|---:|---:|---:|---:|---:|---:|""")
    labels = [
        ("None", "—"),
        *((r["pos"], f"{r['base']} ↔ {r['donor']}") for r in routes),
        ("All", "—"),
    ]
    for i, (pos, ids) in enumerate(labels):
        cells = [str(pos), ids]
        for g in groups:
            cells.extend(
                [g[i]["answer"], f"{gap(g[i]):+.4f}", f"{gap(g[i]) - gap(g[0]):+.4f}"]
            )
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("""
## Scope

The collector checked the pre-swap layer-2 logits against the corresponding
capture on every request. Unswapped first-token logits matched both captures.
The archived pair values show the rank reversal. Rechecking every top-eight
membership requires the full router dumps. With the captures available, run
`python3 flip_router_report.py --check --edge-dumps runs/edge` to verify all
positions, IDs and paired scores against the hashed tensors.

Swapping two logits preserves their multiset. In exact arithmetic softmax
permutes the corresponding probabilities and preserves the sorted top-eight
probabilities. The set comparison uses raw logits. We did not capture rounded
probabilities, actual dispatched expert IDs or downstream route changes in
this sweep. A digit change therefore measures sensitivity to the intervention
through the rest of the model. It cannot isolate an expert's contribution.

These are 44 one-token requests in fixed order on one process with zero cache
reuse, one trial per condition on a selected prompt. The 20 positions share
the same computation. Counts describe this sweep only. The combined intervention
retains the background's other activations and need not reproduce the opposite
background or equal the sum of individual effects.

[Collector](../flip_router.py) · [Pairs](../results/flip/router/routes.json) · [Responses](../results/flip/router/rows.jsonl) · [Configuration](../results/flip/router/config.json)""")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--edge-dumps", type=Path)
    parser.add_argument(
        "--edge", type=Path, default=EDGE, help="Path to matching edge summary.json"
    )
    args = parser.parse_args()
    text = summarize(args.input, args.edge_dumps, args.edge)
    if args.check:
        require(REPORT.read_text() == text, "Stale router report")
    elif args.input == ARCHIVE and args.edge == EDGE:
        REPORT.write_text(text)
    else:
        print(text, end="")
