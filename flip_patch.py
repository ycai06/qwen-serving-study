"""Swap aligned residuals or routing scores before the first generated token."""

import argparse
from pathlib import Path

from flip_bench import BINARY, examples, launch, prepare, run, write
from report import require

LENGTH = 1381
RANGES = {
    "all": (0, LENGTH),
    "early": (865, 1313),
    "late": (1313, 1377),
    "last4": (1377, LENGTH),
    "question": (1369, LENGTH),
    "last": (1380, LENGTH),
    "source": (865, 1369),
    "body": (865, 1377),
}
WIDTH = {"l_last": 8192, "ffn_moe_logits": 256}


def interventions():
    yield "base", "all", []
    yield "self", "all", [("l_last", 35)]
    for region in (
        "all",
        "question",
        "last",
        "late",
        "early",
        "last4",
        "source",
        "body",
    ):
        for layer in range(39):
            yield "swap", region, [("l_last", layer)]
    for region in ("all", "last", "question", "source", "body", "last4"):
        for start, end in [(0, 39), (0, 10), (10, 20), (20, 30), (30, 39)]:
            yield "router", region, [("ffn_moe_logits", i) for i in range(start, end)]


def replace(directory, capture, policy, region, keys, self_only):
    start, stop = RANGES[region]
    other = "extra" if policy == "stock" else "stock"
    for tensor, layer in keys:
        key = f"{tensor}-{layer}"
        length = WIDTH[tensor] * 4

        def read(source, key=key, length=length):
            with (capture / source / (key + ".bin")).open("rb") as stream:
                buf = stream.read(length * LENGTH)
            require(len(buf) == length * LENGTH, "Truncated activation dump")
            return buf

        local = read(policy)
        donor = local if self_only else read(other)
        (directory / (key + ".replace")).write_bytes(
            local[: start * length]
            + donor[start * length : stop * length]
            + local[stop * length :]
        )


def trial(directory, capture, policy, region, keys, self_only, base, case, log):
    replace(directory, capture, policy, region, keys, self_only)
    (directory / "armed").touch()
    try:
        result = run(base, case["prompt"], log, max_tokens=1)
    finally:
        (directory / "armed").unlink()
    require(len(result["raw"]) == 2, "Raw scores missing")
    for tensor, layer in keys:
        key = f"{tensor}-{layer}"
        recorded = directory / (key + ".bin")
        require(
            recorded.stat().st_size == WIDTH[tensor] * 4 * LENGTH,
            "Unexpected patched length",
        )
        recorded.unlink()
        (directory / (key + ".replace")).unlink()
    return result


def collect(args):
    prepare(args.output, BINARY, args.model, "interventions")
    case = examples()[0]
    with (args.output / "rows.jsonl").open("x") as out:
        for policy in ("stock", "extra"):
            directory = args.output / policy
            directory.mkdir()
            (directory / "select").touch()
            log = args.output / f"{policy}.log"
            with launch(
                BINARY,
                args.model,
                policy,
                log,
                env={"FLIP_DIR": directory.resolve(), "FLIP_NO_WRITE": 1},
            ) as base:
                for kind, region, keys in interventions():
                    result = trial(
                        directory,
                        args.capture,
                        policy,
                        region,
                        keys,
                        kind == "self",
                        base,
                        case,
                        log,
                    )
                    write(
                        out,
                        case,
                        result,
                        policy=policy,
                        kind=kind,
                        region=region,
                        keys=keys,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    collect(parser.parse_args())
