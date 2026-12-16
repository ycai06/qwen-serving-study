"""Test an opt-in one-block-per-tile CUDA patch against default and V precision."""

import argparse
import json
import random
import time
from pathlib import Path

from checkpoint_bench import ROOT, post
from flip_bench import examples, fingerprint, launch, prepare
from flip_validation import flags_for
from placement import ORDERS, render
from report import require
from transfer import tasks

BINARY = ROOT / ".work/nosplit-build/bin/llama-server"
POLICIES = ("stock", "whole", "v16", "both")
STRATA = ("ordered-100", "ordered-random", "permuted-100", "permuted-random")


def lookups(block):
    rng = random.Random(4700130 + block)
    items = []
    for i in range(16):
        values = rng.sample(range(101, 1000), 96)
        position = rng.randrange(10, 96)
        names = list(range(96))
        if i % 4 >= 2:
            rng.shuffle(names)
            while names[position] < 10 or names[position] == position:
                rng.shuffle(names)
        target = names[position]
        if i % 2 == 0:
            values[position] = 100
        lines = render(values, target).splitlines()
        for j, name in enumerate(names):
            lines[1 + 2 * j] = f"def item_{name}():"
        items.append(
            {
                "id": f"{block}-{i}",
                "kind": STRATA[i % 4],
                "prompt": "\n".join(lines),
                "expected": str(values[position]),
                "target": str(target),
                "position": position,
            }
        )
    original = examples()[0]
    items.append(dict(original, kind="original", position=59))
    rng.shuffle(items)
    return items


def schedule(block):
    rows = []
    for item in lookups(block):
        rows.append(
            (item["id"], item["kind"], item["prompt"], item["expected"], False, None)
        )
    for item in tasks(10000 + block):
        if item["kind"] == "37":
            continue
        name = item["kind"]
        control = (
            name + "-control",
            name,
            item["follow"],
            item["expected"],
            False,
            item["grammar"],
        )
        pair = [
            (
                name + "-prime",
                name,
                item["prime"],
                item["prime_expected"],
                False,
                item["grammar"],
            ),
            (
                name + "-follow",
                name,
                item["follow"],
                item["expected"],
                True,
                item["grammar"],
            ),
        ]
        rows.extend(
            [control, *pair] if (block // 4 + block % 4) % 2 else [*pair, control]
        )
    return rows


def request(base, prompt, reuse, grammar):
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "seed": 123,
        "temperature": 0,
        "cache_prompt": reuse,
        "max_tokens": 16,
    }
    if grammar:
        payload["grammar"] = grammar
    start = time.perf_counter()
    response = post(base, "/v1/chat/completions", payload)
    seconds = time.perf_counter() - start
    choice = response["choices"][0]
    t = response["timings"]
    require(reuse or t["cache_n"] == 0, "Unplanned reuse")
    return {
        "seconds": seconds,
        "answer": choice["message"]["content"] or "",
        "finish": choice["finish_reason"],
        "prompt_n": t["prompt_n"],
        "cache_n": t["cache_n"],
        "predicted_n": t["predicted_n"],
    }


def collect(args):
    prepare(args.output, BINARY, args.model, "generalize")
    with (args.output / "rows.jsonl").open("x") as out:
        for block in range(args.blocks):
            items = schedule(block)
            for index in ORDERS[block % 4]:
                if time.time() >= args.until:
                    return
                policy = POLICIES[int(index)]
                flags = flags_for("v16" if policy in ("v16", "both") else "stock")
                env = {
                    "GGML_CUDA_MMQ_NO_SPLIT_K": "1"
                    if policy in ("whole", "both")
                    else "0"
                }
                log = args.output / f"{block}-{policy}.log"
                with launch(BINARY, args.model, "stock", log, flags, env) as base:
                    for key, kind, prompt, expected, reuse, grammar in items:
                        if time.time() >= args.until:
                            return
                        result = request(base, prompt, reuse, grammar)
                        row = dict(
                            block=block,
                            policy=policy,
                            id=key,
                            kind=kind,
                            sha256=fingerprint(prompt),
                            expected=expected,
                            reuse=reuse,
                            **result,
                        )
                        print(json.dumps(row), file=out, flush=True)
                        if kind == "original":
                            print(
                                time.strftime("%T"),
                                block,
                                policy,
                                result["answer"],
                                flush=True,
                            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--until", type=int, default=float("inf"))
    collect(parser.parse_args())
