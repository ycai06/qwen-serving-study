"""Independent single-scalar intervention with ordinary checkpointing and full generation."""

import argparse
import json
import math
import re
import struct
from pathlib import Path

from flip_bench import ROOT, examples, fingerprint, launch, prepare, run, write
from flip_bisect_report import digit_scores, load_config
from report import require

BINARY = ROOT / ".work/scalar-build/bin/llama-server"
ARCHIVE = ROOT / "results/flip/scalar"
REPORT = ROOT / "docs/flip-scalar.md"
TRACE = re.compile(r"flip single chan=(\d+) steps=(-?\d+) before=(\S+) after=(\S+)")


def schedule():
    trials = [
        (7, None),
        (7, 0),
        (7, 1),
        (7, 2),
        (7, -1),
        (7, -2),
        (7, 3),
        (7, 4),
        (7, -4),
        (7, 8),
        (7, -8),
        (7, 16),
        (7, -16),
        (7, 32),
        (7, -32),
    ]
    trials.extend((c, 2) for c in range(16) if c != 7)
    trials.extend([(7, 2), (7, 0), (7, 0), (7, 2)])
    return trials


def collect(args):
    prepare(args.output, BINARY, args.model, "scalar")
    case = examples()[0]
    with (args.output / "rows.jsonl").open("x") as out:
        for index, (chan, step) in enumerate(schedule()):
            log = args.output / f"{index}.log"
            env = {} if step is None else {"FLIP_ULP": step, "FLIP_CHANNEL": chan}
            with launch(BINARY, args.model, "stock", log, env=env) as base:
                offset = log.stat().st_size
                result = run(base, case["prompt"], log)
                traces = TRACE.findall(
                    log.read_bytes()[offset:].decode(errors="replace")
                )
                require(
                    len(traces) == int(step is not None),
                    "Unexpected intervention count",
                )
                if traces:
                    c, s, b, a = traces[0]
                    require(int(c) == chan and int(s) == step, "Wrong coordinate")
                    values = [float(b), float(a)]
                else:
                    values = []
                write(out, case, result, channel=chan, step=step, values=values)


def bits(x):
    require(type(x) in (int, float) and abs(x) <= 3.40282347e38, "Invalid scalar")
    packed = struct.pack("<f", x)
    # The probe logs %.9g, enough digits to round-trip any finite float32.
    require(
        float(format(struct.unpack("<f", packed)[0], ".9g")) == x,
        "Unexpected scalar precision",
    )
    return struct.unpack("<I", packed)[0]


def validate(rows, *, published=False):
    case = examples()[0]
    trials = schedule()
    require(len(rows) == len(trials), "Incomplete scalar schedule")
    repeats = {}
    for (c, s), r in zip(trials, rows, strict=True):
        require(
            type(r["channel"]) is int
            and type(r["step"]) is type(s)
            and (c, s) == (r["channel"], r["step"])
            and r["id"] == case["id"]
            and r["sha256"] == fingerprint(case["prompt"]),
            "Wrong scalar case",
        )
        require(
            type(r["prompt_n"]) is int
            and r["prompt_n"] == 1381
            and type(r["cache_n"]) is int
            and r["cache_n"] == 0
            and r["restored"] == []
            and r["created"] == [13, 865, 1377]
            and all(type(x) is int for x in r["created"])
            and r["batches"] == r["raw"] == [],
            "Unexpected checkpoint path",
        )
        require(
            r["finish"] == "stop"
            and isinstance(r["answer"], str)
            and r["answer"].strip()
            and type(r["seconds"]) in (int, float)
            and math.isfinite(r["seconds"])
            and r["seconds"] > 0,
            "Invalid scalar completion",
        )
        if s is None:
            require(r["values"] == [], "Unexpected write")
        else:
            require(
                isinstance(r["values"], list) and len(r["values"]) == 2, "Missing write"
            )
            b, a = map(bits, r["values"])
            require(a - b == (s if b < 2**31 else -s), "Wrong ULP distance")
            if c == 7:
                require(b == bits(1.35324788), "Coordinate value changed")
        digit_scores(r)
        first = r["top"][0]["token"]
        require(first and r["answer"].startswith(first), "Unexpected first token")
        if published:
            # An observed repeatability result, not an assumption for new runs.
            key = (c, 0 if s is None else s)
            observed = (r["answer"], r["top"])
            require(
                repeats.setdefault(key, observed) == observed, "Scalar repeat drift"
            )


def summarize(path):
    load_config(path, "scalar")
    rows = [json.loads(line) for line in (path / "rows.jsonl").read_text().splitlines()]
    validate(rows, published=path.resolve() == ARCHIVE.resolve())
    lines = [
        "# Can one changed float alter the full answer?",
        "",
        (
            "This independent server patch reads and writes four bytes at one channel of the "
            "first row of the first 512-token layer 0 attention projection. That row is prompt "
            "position 13 on the measured schedule. The patch takes no donor file and changes "
            "no subsequent tokens directly. Stock checkpoint writes remain on. Each trial uses "
            "a new server, a short warm-up and one fresh prompt with up to 16 generated tokens."
        ),
        "",
        (
            "Steps count representable float32 values toward positive or negative infinity. "
            "Off disables the callback. Zero writes the original value back. The selected "
            "channel came from the [prefix search](flip-bisect.md). The remaining channels "
            "are neighboring controls. Gap is log P(1) minus log P(5) before sampling."
        ),
        "",
        "| Channel | Steps | Before | After | Gap | Full answer |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for (c, s), r in zip(schedule(), rows, strict=True):
        if s is not None:
            b, a = r["values"]
            values = f"{b:.9g} | {a:.9g}"
        else:
            values = "— | —"
        top = {v["token"]: v["logprob"] for v in r["top"]}
        gap = (
            f"{top['1'] - top['5']:+.4f}"
            if "1" in top and "5" in top
            else "outside top ten"
        )
        lines.append(
            f"| {c} | {s if s is not None else 'off'} | {values} | {gap} | `{r['answer']}` |"
        )
    lines.extend(
        [
            "",
            (
                "The interventions test sensitivity on a selected example. They do not "
                "identify a defective channel or supply a serving fix."
            ),
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.output:
        require(args.model, "Missing model")
        collect(args)
    elif args.check:
        require(summarize(args.input) == REPORT.read_text(), "Scalar report changed")
    elif args.input == ARCHIVE:
        REPORT.write_text(summarize(ARCHIVE))
    else:
        print(summarize(args.input), end="")
