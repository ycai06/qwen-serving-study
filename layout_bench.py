"""Compare two request layouts on an idle llama.cpp chat server."""

import argparse
import json
import os
import random
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from urllib.request import Request, urlopen

from prompt_layout import render

ROOT = Path(__file__).resolve().parent
LAYOUTS = ("False", "True")  # Original archive keys: metadata first, then metadata last.


def schedule(pairs, seed):
    """Generate fresh identifiers and randomize which layout goes first in each pair."""
    rng = random.Random(seed)
    for _ in range(pairs):
        size = rng.choice([48, 96, 192])
        index = rng.randrange(2, 48)
        order = list(LAYOUTS)
        rng.shuffle(order)
        yield {
            "size": size,
            "index": index,
            "order": order,
            "prime_id": f"{rng.getrandbits(64):016x}",
            "follow_id": f"{rng.getrandbits(64):016x}",
        }


def recorded_schedule():
    """Recover the workload and order from the original file, including both reseeds."""
    from analysis import load_rows

    for row in load_rows():
        case = {key: row[key] for key in ("size", "index", "prime_id", "follow_id")}
        # The original runner inserted measurements in execution order.
        yield dict(case, order=list(row["pair"]))


def ask(base_url, model, module, index, identifier, optimized, reuse):
    prompt = render(module, f"What does item_{index}() return?", identifier, optimized)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": 123,
        "max_tokens": 16,
        "cache_prompt": reuse,
    }
    start = time.monotonic()
    request = Request(base_url.rstrip("/") + "/v1/chat/completions",
                      json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=90) as response:
        data = json.load(response)
    elapsed = time.monotonic() - start
    timings = data.get("timings") or {}
    if "cache_n" not in timings or "prompt_n" not in timings:
        raise ValueError("This benchmark requires llama.cpp cache_n and prompt_n timings.")
    answer = data["choices"][0]["message"]["content"] or ""
    return {
        "seconds": elapsed,
        "answer": answer,
        "correct": answer.strip() == str(index * 3),
        "timings": timings,
    }


def run_pair(case, base_url, model):
    module = "\n".join(f"def item_{i}():\n    return {3*i}" for i in range(case["size"]))
    measurements = {}
    for key in case["order"]:
        optimized = key == "True"
        ask(base_url, model, module, 1, case["prime_id"], optimized, False)
        measurements[key] = ask(base_url, model, module, case["index"],
                                case["follow_id"], optimized, True)
    return dict(case, pair=measurements)


def summarize(rows):
    lines = [
        "# Prompt layout experiment",
        "",
        "Both layouts enable caching for follow-ups. Original places the changing ID first. "
        "Patched moves it after the module. Each measurement follows an untimed prime.",
        "",
        "| Functions | Pairs | Median seconds (original / patched) | Exact (original / patched) "
        "| Median reused tokens (original / patched) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for size in sorted({row["size"] for row in rows}):
        pairs = [row["pair"] for row in rows if row["size"] == size]
        arms = [[pair[key] for pair in pairs] for key in LAYOUTS]
        times = [f"{median(x['seconds'] for x in arm):.3f}" for arm in arms]
        scores = [str(sum(x["correct"] for x in arm)) for arm in arms]
        reused = [str(median(x["timings"]["cache_n"] for x in arm)) for arm in arms]
        lines.append(f"| {size} | {len(pairs)} | {' / '.join(times)} | "
                     f"{' / '.join(scores)} | {' / '.join(reused)} |")
    return "\n".join(lines) + "\n"


def new_directory(destination):
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=False)
        return destination
    parent = ROOT / "runs"
    parent.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="layout-", dir=parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument("--pairs", type=int, default=12, help="random pairs (default 12)")
    workload.add_argument("--replay-archive", action="store_true",
                          help="replay all 647 archived cases with their recorded IDs and order")
    parser.add_argument("--seed", type=int, default=3701, help="random workload seed")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--base-url", default=os.getenv("QWEN_BASE", "http://127.0.0.1:8080"))
    parser.add_argument("--output-dir", type=Path, help="new directory (default runs/layout-*)")
    parser.add_argument("--dry-run", action="store_true", help="validate schedule offline without writes")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    cases = list(recorded_schedule() if args.replay_archive else schedule(args.pairs, args.seed))
    print(f"{len(cases)} pairs, {4 * len(cases)} requests including primes.")
    if args.dry_run:
        return
    try:
        output = new_directory(args.output_dir)
    except FileExistsError:
        parser.error("Choose a new output directory. Existing runs are protected.")
    print(f"Writing to {output}", flush=True)
    config = {
        "model": args.model,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "replay_archive": args.replay_archive,
        "pairs": len(cases),
        "seed": None if args.replay_archive else args.seed,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    rows = []
    with (output / "layout.jsonl").open("x", encoding="utf-8") as stream:
        for case in cases:
            row = run_pair(case, args.base_url, args.model)
            print(json.dumps(row), file=stream, flush=True)
            rows.append(row)
    summary = summarize(rows)
    (output / "LAYOUT.md").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
