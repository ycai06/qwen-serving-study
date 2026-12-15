"""Measure checkpoint placement on independent, matched two-request trials."""

import argparse
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

from checkpoint_bench import FLAGS, ROOT, ask, memory, server
from cpu_sessions import digest

POLICIES = ("stock", "extra", "shift68", "shift32")
ORDERS = ("0132", "1203", "2310", "3021")
DISTANCES = (1, 2, 3, 4, 5, 6, 12, 35, 36, 37, 48)
KINDS = ("repeat", "question", *map(str, DISTANCES))
BINARY = ROOT / ".work/placement-build/bin/llama-server"


def order(block):
    return [POLICIES[int(index)] for index in ORDERS[block % 4]]


def render(values, target):
    source = "\n".join(f"def item_{i}():\n    return {v}" for i, v in enumerate(values))
    return (
        "Read the Python source. Return only the integer from the requested function.\n"
        + source
        + f"\nWhat does item_{target}() return?"
    )


def cases(block):
    rng = random.Random(927401 + block)
    values = rng.sample(range(100, 1000), 97)
    result = []
    for kind in KINDS:
        target = 96 - int(kind) if kind.isdigit() else 43
        after = values[:96]
        if kind.isdigit():
            after[target] = values[-1]
        prime = 68 if kind == "question" else target
        result.append(
            {
                "kind": kind,
                "prime": render(values[:96], prime),
                "follow": render(after, target),
                "prime_expected": str(values[prime]),
                "expected": str(after[target]),
            }
        )
    rng.shuffle(result)
    return result


def fingerprint(case):
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((ROOT / "results/checkpoints/weights.json").read_text())
    if args.model.name != manifest[0]["file"] or any(
        digest(args.model.with_name(shard["file"])) != shard["sha256"]
        for shard in manifest
    ):
        raise ValueError("Expected both pinned weight shards")
    config = {
        "flags": FLAGS,
        "ubatch": 512,
        "weights": manifest,
        "binary_sha256": digest(BINARY),
        "server_impl_sha256": digest(BINARY.with_name("libllama-server-impl.so")),
        "patch_sha256": digest(ROOT / "patches/placement.patch"),
        "start_utc": int(time.time()),
        "gpu": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def collect(args, generator=cases, *, all_controls=False):
    prepare(args)
    with (args.output / "trials.jsonl").open("x") as out:
        for block in range(args.blocks):
            items = generator(block)
            for policy in order(block):
                if time.time() >= args.until:
                    return
                log = args.output / f"{block}-{policy}.log"
                with server(
                    BINARY, args.model, "stock-512", log, policy_override=policy
                ) as (base, pid):
                    ask(base, "Return only the number 7.", False, log)
                    rows = []
                    for case in items:
                        if time.time() >= args.until:
                            return
                        prime = ask(
                            base, case["prime"], False, log, grammar=case.get("grammar")
                        )
                        follow = ask(
                            base, case["follow"], True, log, grammar=case.get("grammar")
                        )
                        rows.append(
                            {
                                "block": block,
                                "policy": policy,
                                "kind": case["kind"],
                                "sha256": fingerprint(case),
                                "prime": prime,
                                "follow": follow,
                            }
                        )
                    if policy == "stock" or all_controls:
                        for row, case in zip(rows, items, strict=True):
                            row["control"] = ask(
                                base,
                                case["follow"],
                                False,
                                log,
                                grammar=case.get("grammar"),
                            )
                    rows[-1]["memory"] = memory(pid)
                    for row in rows:
                        print(json.dumps(row), file=out)
                    out.flush()
                    print(time.strftime("%T"), block, policy, len(rows), flush=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--until", type=int, default=float("inf"))
    return parser.parse_args()


if __name__ == "__main__":
    collect(arguments())
