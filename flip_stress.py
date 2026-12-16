"""Stress four numerical policies over the original split sweep and four selected prompts."""

from itertools import groupby

from flip_bench import arguments, launch, prepare, run, write
from flip_controls import controls
from flip_inputs import examples, heldout
from flip_mmq import BINARY
from flip_validation import flags_for
from placement import ORDERS
from report import require

POLICIES = ("stock", "whole", "v16", "both")
SPLITS = (None, *(env["FLIP_SPLIT"] for *_, env in controls() if "FLIP_SPLIT" in env))


def cases():
    """Reuse both validation failures and the rename-only diagnostic as stress cases."""
    files = {case["id"]: case for case in [*examples(), *heldout()]}
    return [files[key] for key in ("original", "heldout-011", "heldout-212", "rename")]


def schedule(*, kv16=False):
    items = cases()
    for block, split in enumerate(SPLITS):
        if kv16:
            for case in items:
                yield block, split, "kv16", case
            continue
        for index in ORDERS[block % len(ORDERS)]:
            for case in items:
                yield block, split, POLICIES[int(index)], case


def collect(args, *, kv16=False):
    prepare(args.output, BINARY, args.model, "stress-kv16" if kv16 else "stress")
    with (args.output / "rows.jsonl").open("x") as out:
        for (block, split, policy), group in groupby(
            schedule(kv16=kv16), key=lambda row: row[:3]
        ):
            flags = flags_for(
                "kv16" if kv16 else "v16" if policy in ("v16", "both") else "stock"
            )
            env = {"FLIP_NO_WRITE": 1}
            if split is not None:
                env["FLIP_SPLIT"] = split
            if policy in ("whole", "both"):
                env["FLIP_MMQ"] = "all"
            log = args.output / f"{block}-{policy}.log"
            with launch(BINARY, args.model, "stock", log, flags, env) as base:
                for _, _, _, case in group:
                    result = run(base, case["prompt"], log, scores=False)
                    require(
                        len(result["raw"]) == 2 and result["batches"],
                        "Missing diagnostic traces",
                    )
                    require(
                        not result["created"]
                        and not result["restored"]
                        and result["cache_n"] == 0,
                        "Unexpected cache activity",
                    )
                    write(
                        out,
                        case,
                        result,
                        block=block,
                        split=split,
                        policy=policy,
                        expected=case["expected"],
                        target=case["target"],
                        scores=False,
                        gap=result["raw"][0] - result["raw"][1],
                    )


if __name__ == "__main__":
    collect(arguments(selectable=False))
