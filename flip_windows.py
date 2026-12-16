"""Which changed rows of the first layer are sufficient to change the first digit?"""

import argparse
from pathlib import Path

from flip_bench import BINARY, examples, launch, prepare, run, write
from report import require

REGIONS = ((977, 993), (1089, 1121), (1201, 1249), (1313, 1377), (1377, 1381))
WIDTH = {"linear_attn_out-0": 2048, "l_last-0": 8192, "ffn_moe_logits-0": 256}


def collect(args):
    prepare(args.output, BINARY, args.model, "windows")
    case = examples()[0]
    with (args.output / "rows.jsonl").open("x") as out:
        for policy in ("stock", "extra"):
            other = "extra" if policy == "stock" else "stock"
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
                for name, width in WIDTH.items():
                    n = width * 4
                    local, donor = [
                        (args.capture / p / (name + ".bin")).read_bytes()[: 1381 * n]
                        for p in (policy, other)
                    ]
                    require(len(local) == len(donor) == 1381 * n, "Short dump")
                    for mask in range(32):
                        replacement = bytearray(local)
                        for bit, (a, b) in enumerate(REGIONS):
                            if mask & (1 << bit):
                                replacement[a * n : b * n] = donor[a * n : b * n]
                        if mask == 31:
                            require(
                                replacement == donor,
                                "Unexplained difference outside windows",
                            )
                        (directory / (name + ".replace")).write_bytes(replacement)
                        (directory / "armed").touch()
                        try:
                            result = run(base, case["prompt"], log, max_tokens=1)
                        finally:
                            (directory / "armed").unlink()
                        path = directory / (name + ".bin")
                        require(
                            path.read_bytes() == local,
                            "Unexpected pre-intervention values",
                        )
                        path.unlink()
                        (directory / (name + ".replace")).unlink()
                        write(out, case, result, policy=policy, tensor=name, mask=mask)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    collect(parser.parse_args())
