"""Matched test of the precision workaround on the original placement binary."""

import random
import re
from itertools import groupby

from checkpoint_bench import FLAGS
from flip_bench import arguments, launch, prepare, write
from flip_inputs import examples, heldout
from flip_request import run
from placement import ORDERS

POLICIES = ("stock", "extra", "v16", "kv16")


def schedule():
    files = list(heldout())
    for block in range(32):
        items = files[8 * block : 8 * block + 8] + [examples()[0]]
        random.Random(97132 + block).shuffle(items)
        for index in ORDERS[block % 4]:
            for item in items:
                yield block, POLICIES[int(index)], item


def flags_for(policy):
    flags = FLAGS.copy()
    if policy in ("v16", "kv16"):
        flags[flags.index("--cache-type-v") + 1] = "f16"
    if policy == "kv16":
        flags[flags.index("--cache-type-k") + 1] = "f16"
    return flags


def collect(args):
    prepare(args.output, args.binary, args.model, "validation")
    with (args.output / "rows.jsonl").open("x") as out:
        for (block, policy), group in groupby(schedule(), lambda row: row[:2]):
            log = args.output / f"{block}-{policy}.log"
            mode = "extra" if policy == "extra" else "stock"
            with launch(args.binary, args.model, mode, log, flags_for(policy)) as base:
                mib = float(
                    re.search(
                        r"CUDA0 KV buffer size =\s*([\d.]+) MiB", log.read_text()
                    )[1]
                )
                for _, _, case in group:
                    result = run(base, case["prompt"], log, scores=False)
                    write(out, case, result, block=block, policy=policy, kv_mib=mib)


if __name__ == "__main__":
    collect(arguments())
