"""Exploratory reversal of edit position on a fresh 48-function file."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from checkpoint_bench import ask, server
from cpu_sessions import CPU_FLAGS, POLICIES, ROOT, prompts


def reverse_inputs():
    for prompt, expected, edit in prompts(200, 48, "mixed"):
        # Exchange the two function names and their positions in the source.
        lines = prompt.splitlines()
        for j in (0, 1):
            a, b = 1 + 24 * 2 + j, 1 + 46 * 2 + j
            lines[a], lines[b] = lines[b], lines[a]
        swapped = "\n".join(lines).replace("item_24(", "TEMP(")
        yield (
            swapped.replace("item_46(", "item_24(").replace("TEMP(", "item_46("),
            expected,
            edit,
        )


def collect(binary, model, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    output.mkdir(parents=True, exist_ok=False)
    with (output / "reverse.jsonl").open("x") as stream:
        for block in (0, 1):
            for arm in POLICIES[:: 1 if block == 0 else -1]:
                log = output / f"{block}-{arm}.log"
                with server(binary, model, arm, log, flags=CPU_FLAGS) as (base, _):
                    ask(base, "Return only the number 7.", False, log)
                    turns = []
                    for i, (prompt, expected, edit) in enumerate(reverse_inputs()):
                        response = ask(base, prompt, i > 0, log)
                        turns.append(
                            dict(
                                response,
                                expected=expected,
                                edit=edit,
                                sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                            )
                        )
                    print(
                        json.dumps({"block": block, "arm": arm, "turns": turns}),
                        file=stream,
                        flush=True,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(ROOT / ".work/build/bin/llama-server", args.model, args.output)
