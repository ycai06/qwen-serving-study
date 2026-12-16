"""Collect aligned activation dumps on fresh prompts. Dumps remain local."""

import argparse
from pathlib import Path

from flip_bench import BINARY, examples, launch, prepare, run, write


def capture(args):
    prepare(args.output, BINARY, args.model, "capture")
    case = examples()[0]
    with (args.output / "rows.jsonl").open("x") as out:
        for policy in ("stock", "extra"):
            directory = args.output / policy
            directory.mkdir()
            log = args.output / f"{policy}.log"
            with launch(
                BINARY,
                args.model,
                policy,
                log,
                env={"FLIP_DIR": directory.resolve(), "FLIP_NO_WRITE": 1},
            ) as base:
                (directory / "armed").touch()
                try:
                    result = run(base, case["prompt"], log)
                finally:
                    (directory / "armed").unlink()
                write(out, case, result, policy=policy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    capture(parser.parse_args())
