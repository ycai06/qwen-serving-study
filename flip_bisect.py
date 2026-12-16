"""Locate an adjacent first-digit decision on a path between two captured projections."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

from flip_bench import examples, launch, prepare, run, write
from flip_mmq import BINARY
from report import require

NAME = "linear_attn_out-0"
WIDTH = 2048
LENGTH = 1381
SIZE = WIDTH * LENGTH
REGIONS = [(0, 0), (13, 525), (865, 1377), (0, LENGTH)]


def collect(args):
    prepare(args.output, BINARY, args.model, "bisect")
    case = examples()[0]
    baseline, donor = [
        (args.capture / f"stock-{mode}-1" / (NAME + ".bin")).read_bytes()[: SIZE * 4]
        for mode in ["baseline", "one-tile"]
    ]
    require(len(baseline) == len(donor) == SIZE * 4, "Bad shape")
    work = args.output / "temp"
    work.mkdir()
    (work / "select").touch()
    log = args.output / "stock.log"
    env = {"FLIP_DIR": work.resolve(), "FLIP_NO_WRITE": 1}
    with (
        (args.output / "rows.jsonl").open("x") as out,
        launch(BINARY, args.model, "stock", log, env=env) as base,
    ):

        def test(a, b, kind):
            patched = baseline[: a * 4] + donor[a * 4 : b * 4] + baseline[b * 4 :]
            (work / (NAME + ".replace")).write_bytes(patched)
            (work / "armed").touch()
            try:
                result = run(base, case["prompt"], log, max_tokens=1)
            finally:
                (work / "armed").unlink()
            recorded = work / (NAME + ".bin")
            require(recorded.read_bytes() == baseline, "Baseline mismatch")
            recorded.unlink()
            write(
                out,
                case,
                result,
                kind=kind,
                start=a,
                end=b,
                tensor=hashlib.sha256(patched).hexdigest(),
            )
            return result["answer"]

        outcomes = [test(a * WIDTH, b * WIDTH, "region") for a, b in REGIONS]
        require(outcomes[0] != outcomes[-1], "Endpoints do not differ")
        low, high = 0, SIZE
        while high - low > 1:
            pivot = (low + high) // 2
            if test(0, pivot, "search") == outcomes[0]:
                low = pivot
            else:
                high = pivot
        for bound in (high, low, low, high):
            test(0, bound, "confirm")
        test(low, high, "single")
        test(low // WIDTH * WIDTH, (low // WIDTH + 1) * WIDTH, "token")
        summary = {
            "index": low,
            "token": low // WIDTH,
            "channel": low % WIDTH,
            "before": struct.unpack_from("<f", baseline, 4 * low)[0],
            "after": struct.unpack_from("<f", donor, 4 * low)[0],
        }
        (args.output / "edge.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    collect(parser.parse_args())
