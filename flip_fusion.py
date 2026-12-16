"""Probe the host fusion dispatcher without disabling allocation dependencies."""

import re

from flip_bench import ROOT, arguments, examples, launch, prepare, run, write
from report import require

BINARY = ROOT / ".work/fusion-build/bin/llama-server"
PATTERN = re.compile(r"flip fusion op=(\S+) skipped=(\d+) fused=(\d+) example=(.*)")


def collect(args):
    prepare(args.output, BINARY, args.model, "fusion")
    case = examples()[0]
    with (args.output / "rows.jsonl").open("x") as out:
        ops = ["baseline", "ALL"]
        for op in ops:
            for policy in ("stock", "extra"):
                log = args.output / f"{op}-{policy}.log"
                env = {"FLIP_FUSION_TRACE": 1, "FLIP_NO_WRITE": 1}
                if op != "baseline":
                    env["FLIP_SKIP_OP"] = op
                with launch(BINARY, args.model, policy, log, env=env) as base:
                    results = [
                        run(base, case["prompt"], log, scores=False) for _ in range(2)
                    ]
                counters = {
                    name: [int(skip), int(fused)]
                    for name, skip, fused, _ in PATTERN.findall(log.read_text())
                }
                require(counters, "Missing dispatch counts")
                if op == "baseline":
                    ops.extend(name for name in sorted(counters) if name not in ops)
                for index, result in enumerate(results):
                    write(
                        out,
                        case,
                        result,
                        policy=policy,
                        skipped=op,
                        repeat=index,
                        counters=counters,
                    )


if __name__ == "__main__":
    collect(arguments(selectable=False))
