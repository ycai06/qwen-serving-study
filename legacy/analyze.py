"""Print reliability results from archived or newly recorded complete blocks offline."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median


def report(rows):
    print(f"# Paired Qwen results\n\n{len(rows)} complete four-trial blocks.")
    for mode in ["chat", "raw"]:
        group = [r for r in rows if r["mode"] == mode]
        if not group:
            continue
        flips = Counter()
        unstable = Counter()
        ratios = []
        examples = []
        for row in group:
            arms = [[t for t in row["trials"] if t["cache"] == flag] for flag in [False, True]]
            if any(len(arm) != 2 for arm in arms):
                raise ValueError("Each block requires two trials per cache mode")
            before, after = (arm[0] for arm in arms)
            flips[before["exact"], after["exact"]] += 1
            for flag, arm in enumerate(arms):
                unstable[flag] += arm[0]["answer"] != arm[1]["answer"]
            times = [median(t["seconds"] for t in arm) for arm in arms]
            ratios.append(times[0] / times[1])
            if before["exact"] != after["exact"] and len(examples) < 3:
                examples.append((row["size"], row["index"], before["answer"], after["answer"]))
        print(f"\n## {mode.title()}\n\nAcross {len(group)} blocks the median within-question speed "
              f"ratio was {median(ratios):.2f}×. On the first observation per arm, {flips[True, False]} "
              f"changed from correct to incorrect and {flips[False, True]} from incorrect to correct. "
              f"Within-mode reruns differed in exact text in {unstable[0]} uncached blocks and "
              f"{unstable[1]} cached blocks.\n")
        for size, index, before, after in examples:
            print(f"- {size} functions, question {index}, expected {3*index}. "
                  f"Uncached {before!r}. Cached {after!r}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=Path(__file__).with_name("reliability.jsonl"))
    args = parser.parse_args()
    with args.input.open(encoding="utf-8") as stream:
        report([json.loads(line) for line in stream])
