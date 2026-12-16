"""Reproduce the selected two-ULP change and track downstream activation differences."""

import argparse
import struct
from pathlib import Path

from flip_bench import examples, launch, prepare, run, write
from flip_bisect import NAME, SIZE
from flip_mmq import BINARY
from report import require


def collect(args):
    prepare(args.output, BINARY, args.model, "edge")
    case = examples()[0]
    baseline, donor = [
        (args.capture / f"stock-{mode}-1" / (NAME + ".bin")).read_bytes()[: SIZE * 4]
        for mode in ["baseline", "one-tile"]
    ]
    index = 26631
    a, b = [struct.unpack_from("<I", v, 4 * index)[0] for v in (baseline, donor)]
    require(b - a == 2, "Selected change differs")
    with (args.output / "rows.jsonl").open("x") as out:
        for delta in [0, 2, 1, -1, -2, 4, -4, 8, -8, 0, 2]:
            directory = (
                args.output / str(delta)
                if delta in (0, 2) and not (args.output / str(delta)).exists()
                else args.output / f"repeat-{delta}"
            )
            directory.mkdir()
            if directory.name.startswith("repeat"):
                (directory / "select").touch()
            replacement = bytearray(baseline)
            struct.pack_into("<I", replacement, index * 4, a + delta)
            (directory / (NAME + ".replace")).write_bytes(replacement)
            log = args.output / (directory.name + ".log")
            with launch(
                BINARY,
                args.model,
                "stock",
                log,
                env={"FLIP_DIR": directory.resolve(), "FLIP_NO_WRITE": 1},
            ) as base:
                (directory / "armed").touch()
                try:
                    result = run(base, case["prompt"], log, max_tokens=1)
                finally:
                    (directory / "armed").unlink()
                require(
                    (directory / (NAME + ".bin")).read_bytes() == baseline,
                    "Unexpected preimage",
                )
                write(out, case, result, delta=delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    collect(parser.parse_args())
