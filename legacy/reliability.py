"""Counterbalanced chat and raw completion study. Four measured requests per block."""

import argparse
import json
import random
import re
from statistics import median

from benchmark import MODEL, check_router, new_run, post


def measure(mode, size, index, cache):
    source = "\n".join(f"def item_{i}():\n    return {3*i}" for i in range(size))
    prompt = f"Read this Python module. Answer with only the integer.\n{source}\nWhat does item_{index}() return?"
    args = dict(model=MODEL, temperature=0, seed=123, cache_prompt=cache)
    if mode == "chat":
        messages = [dict(role="user", content=prompt)]
        data, elapsed = post("/v1/chat/completions", dict(args, messages=messages, max_tokens=16))
        answer = data["choices"][0]["message"]["content"] or ""
    else:
        data, elapsed = post("/completion", dict(args, prompt=prompt + "\nAnswer:", n_predict=16))
        answer = data["content"]
    integers = re.findall(r"-?\d+", answer)
    return dict(answer=answer, exact=answer.strip() == str(3 * index),
                first_integer=bool(integers) and integers[0] == str(3 * index),
                seconds=elapsed, timings=data.get("timings"), usage=data.get("usage"))


def summarize(rows):
    lines = [
        "# Cache reliability experiment",
        "",
        "Each block tests both conditions twice. Latency excludes a fresh prime before each request.",
        "",
        "| Format | Functions | Blocks | Off/on exact | Off/on median seconds "
        "| Within-off disagreements | Within-on disagreements | Between conditions (first repeat) |",
        "|---|---:|---:|---|---|---:|---:|---:|",
    ]
    for mode, size in sorted({(r["mode"], r["size"]) for r in rows}):
        group = [r for r in rows if (r["mode"], r["size"]) == (mode, size)]
        arms = [[[trial for trial in r["trials"] if trial["cache"] == flag] for r in group]
                for flag in [False, True]]
        scores = [sum(t["exact"] for pair in arm for t in pair) for arm in arms]
        latency = [round(median(t["seconds"] for pair in arm for t in pair), 3) for arm in arms]
        diff = [sum(a["answer"] != b["answer"] for a, b in arm) for arm in arms]
        between = sum(a[0]["answer"] != b[0]["answer"] for a, b in zip(*arms))
        lines.append(f"| {mode} | {size} | {len(group)} | {scores[0]}/{scores[1]} of "
                     f"{2 * len(group)} each | {latency} | {diff[0]} | {diff[1]} | {between} |")
    return "\n".join(lines) + "\n"


def schedule():
    rng = random.Random(461)
    cases = [(mode, size, index) for mode in ["raw", "chat"]
             for size in [48, 96, 192] for index in range(2, 48)]
    rng.shuffle(cases)
    for mode, size, index in cases:
        first = rng.choice([False, True])
        yield mode, size, index, [first, not first, not first, first]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=48, help="1–276 blocks (archive used 48)")
    args = parser.parse_args()
    if not 1 <= args.blocks <= 276:
        parser.error("Expected 1–276 blocks")
    output = new_run("reliability")
    rows = []
    with (output / "reliability.jsonl").open("x", encoding="utf-8") as out:
        for mode, size, index, order in list(schedule())[:args.blocks]:
            check_router()
            trials = []
            for cache in order:
                prime = measure(mode, size, 1, False)
                row = measure(mode, size, index, cache)
                trials.append(dict(cache=cache, prime_seconds=prime["seconds"], **row))
            block = dict(mode=mode, size=size, index=index, trials=trials)
            print(json.dumps(block), file=out, flush=True)
            rows.append(block)
    (output / "RELIABILITY.md").write_text(summarize(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
