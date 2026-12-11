"""Measure total elapsed request time as more questions share the same code."""

import argparse
import json
import random
from pathlib import Path

from checkpoint_bench import ROOT, ask, server
from workloads import render

POLICIES = ["stock-512", "extra-512"]
SEEDS = [631, 1049, 1733, 2003]


def questions(seed):
    rng = random.Random(seed)
    values = rng.sample(range(100, 1000), 48)
    order = rng.sample(range(10, 48), 7)
    for index in order:
        yield render(index, values), str(values[index])


def collect(binary, model, output):
    output.mkdir(parents=True, exist_ok=False)
    with (output / "sessions.jsonl").open("x") as stream:
        for block in (0, 1):
            for arm in POLICIES if block == 0 else reversed(POLICIES):
                log = output / f"{block}-{arm}.log"
                with server(binary, model, arm, log) as (base, _):
                    ask(base, "Return only the number 7.", False, log)
                    for seed in SEEDS[block::2]:
                        turns = []
                        for index, (prompt, expected) in enumerate(questions(seed)):
                            response = ask(base, prompt, index > 0, log)
                            turns.append(dict(response, expected=expected))
                        record = dict(block=block, arm=arm, seed=seed, turns=turns)
                        print(json.dumps(record), file=stream, flush=True)
                        print(seed, arm, round(sum(t["seconds"] for t in turns), 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / ".work/build/bin/llama-server")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.binary, args.model, args.output)
