"""Recompute the archived Qwen layout study. Uses only the Python standard library."""

import argparse
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "layout.jsonl"
REPORT = ROOT / "docs" / "layout-results.md"
DIGEST = "c5c4d1cc65cc5a87b3147d52be213dc9f01c1d364d45c2a495c207954b5b00bd"
# One-based, inclusive row ranges from the run log. The rows lack timestamps.
SEGMENTS = (("Original", 1, 313), ("First restart", 314, 331), ("Second restart", 332, 647))
SIZES = (48, 96, 192)
DRAWS = 5000
SEED = 3701


def validate(row, seen_ids):
    if row["size"] not in SIZES or row["index"] not in range(2, 48):
        raise ValueError("unexpected module length or question index")
    for key in ("prime_id", "follow_id"):
        identifier = row[key]
        if not re.fullmatch("[0-9a-f]{16}", identifier) or identifier in seen_ids:
            raise ValueError(f"invalid or reused {key}")
        seen_ids.add(identifier)
    if set(row["pair"]) != {"False", "True"}:
        raise ValueError("expected one original and one patched measurement")
    counts = []
    for arm in row["pair"].values():
        if arm["correct"] is not (arm["answer"].strip() == str(3 * row["index"])):
            raise ValueError("exact score disagrees with the recorded answer")
        t = arm["timings"]
        for key in ("cache_n", "prompt_n", "predicted_n"):
            if type(t[key]) is not int or t[key] < 0:
                raise ValueError(f"invalid token count {key}")
        counts.append(t["cache_n"] + t["prompt_n"])
        times = (arm["seconds"], t["prompt_ms"], t["predicted_ms"])
        if any(not math.isfinite(v) or v < 0 for v in times) or arm["seconds"] == 0:
            raise ValueError("invalid timing")
        if t["prompt_ms"] + t["predicted_ms"] > 1000 * arm["seconds"] + 1:
            raise ValueError("server timing exceeds client wall time")
    if counts[0] != counts[1]:
        raise ValueError("unequal total input tokens in the pair")


def load_rows():
    raw = INPUT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("The archive changed. Restart boundaries only apply to the original file.")
    rows = []
    seen_ids = set()
    for number, line in enumerate(raw.splitlines(), 1):
        try:
            row = json.loads(line)
            validate(row, seen_ids)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"Invalid record at line {number}: {error}") from error
        row["line"] = number
        rows.append(row)
    if len(rows) != SEGMENTS[-1][2]:
        raise ValueError("incomplete study")
    return rows


def quantile(values, q):
    """Linear interpolation at the zero-based rank (n - 1) * q."""
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def arms(row):
    return row["pair"]["False"], row["pair"]["True"]


def saving(row):
    original, patched = arms(row)
    return original["seconds"] - patched["seconds"]


def interval(values, statistic, seed):
    rng = random.Random(seed)
    samples = [statistic(rng.choices(values, k=len(values))) for _ in range(DRAWS)]
    return quantile(samples, 0.025), quantile(samples, 0.975)


def question_summary(rows, size):
    groups = defaultdict(list)
    for row in rows:
        groups[row["index"]].append(row)
    times, scores = [], []
    for index in sorted(groups):
        group = groups[index]
        times.append(median(saving(row) for row in group))
        scores.append(mean(100 * (b["correct"] - a["correct"]) for a, b in map(arms, group)))
    low, high = interval(times, median, SEED + size)
    lower, upper = interval(scores, mean, SEED + size)
    counts = [len(group) for group in groups.values()]
    return (f"| {size} | {len(groups)} | {min(counts)}–{max(counts)} | "
            f"{median(times):.3f} [{low:.3f}, {high:.3f}] | "
            f"{mean(scores):+.2f} [{lower:+.2f}, {upper:+.2f}] |")


def timing_summary(rows):
    paired = list(map(arms, rows))
    original, patched = zip(*paired)
    correct_a = sum(a["correct"] for a in original)
    correct_b = sum(b["correct"] for b in patched)
    lost = sum(a["correct"] and not b["correct"] for a, b in paired)
    gained = sum(b["correct"] and not a["correct"] for a, b in paired)
    return (f"{len(rows)} | {median(a['seconds'] for a in original):.3f} / "
            f"{median(b['seconds'] for b in patched):.3f} | "
            f"{median(map(saving, rows)):.3f} | {correct_a} / {correct_b} | {lost} / {gained} |")


def render(rows):
    by_size = {size: [r for r in rows if r["size"] == size] for size in SIZES}
    faster = sum(saving(row) > 0 for row in rows)
    original_hits = sum(a["correct"] for a, _ in map(arms, rows))
    patched_hits = sum(b["correct"] for _, b in map(arms, rows))
    questions = len({row["index"] for row in rows})
    combinations = len({(row["size"], row["index"]) for row in rows})
    lines = [
        "# Where the follow-up time went",
        "",
        f"Moving the request ID behind the source file was faster in **{faster} of {len(rows)} pairs**. "
        "Both layouts used prompt caching and the same pair of fresh identifiers for each trial. "
        "The server spent less time processing the prompt, while generation still took about 50 ms. "
        f"Exact scores totaled {original_hits}/{len(rows)} for the original and "
        f"{patched_hits}/{len(rows)} for the patch.",
        "",
        "Each pair compares two follow-ups on the same local Qwen4-35B-A3B setup. Each layout "
        "first received an untimed request about the same file. Follow-up latency is client wall "
        "time through the complete answer, excluding the prime. Every original / patched comparison "
        "below lists the original first. Positive savings mean the patch was faster.",
        "",
        "## Paired outcomes by file length",
        "",
        "| Functions | Pairs | Median seconds | Median paired saving, s | Exact answers | Lost / gained |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for size, sample in by_size.items():
        lines.append(f"| {size} | {timing_summary(sample)}")
    lines += [
        "",
        "Lost means a correct answer became incorrect. Gained is the reverse. The paired saving "
        "subtracts the patched time from the original time on each trial before taking the median.",
        "",
        "| Functions | Timing in seconds | Min | p50 | p95 | Max |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for size, sample in by_size.items():
        for label, values in [
            ("Original", [a["seconds"] for a, _ in map(arms, sample)]),
            ("Patched", [b["seconds"] for _, b in map(arms, sample)]),
            ("Paired saving", list(map(saving, sample))),
        ]:
            lines.append(f"| {size} | {label} | {min(values):.3f} | {median(values):.3f} | "
                         f"{quantile(values, .95):.3f} | {max(values):.3f} |")
    lines += [
        "",
        "## Server counters",
        "",
        "The server reports tokens reused from cache and tokens processed for the current prompt. "
        "Processed tokens include both replayed context and fresh input. The log cannot distinguish "
        "them. The total input count matched within every pair. Server times exclude client overhead.",
        "",
        "| Functions | Layout | Median reused | Processed p50 [min, max] | Prompt p50, ms | Generation p50, ms | Median output tokens |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for size, sample in by_size.items():
        for label, arm in zip(("Original", "Patched"), zip(*map(arms, sample))):
            metrics = [a["timings"] for a in arm]
            processed = [m["prompt_n"] for m in metrics]
            lines.append(f"| {size} | {label} | {median(m['cache_n'] for m in metrics):g} | "
                         f"{median(processed):g} [{min(processed)}, {max(processed)}] | "
                         f"{median(m['prompt_ms'] for m in metrics):.1f} | "
                         f"{median(m['predicted_ms'] for m in metrics):.1f} | "
                         f"{median(m['predicted_n'] for m in metrics):g} |")
    lines += [
        "",
        "## How much does repetition matter?",
        "",
        f"These {len(rows)} pairs cover {questions} distinct function indices and {combinations} "
        "file-length and index combinations. Each synthetic function returns three times its index. "
        "A shortcut can solve the task without reading the source. Longer files add distractors, "
        "while the queried functions always sit in the first 48 positions.",
        "",
        "Each index now counts once per length. Timing uses the median of per-index median savings. "
        "Accuracy uses the mean per-index change in exact-match rate, patched minus original, in "
        "percentage points. Brackets show the middle 95% of 5,000 bootstrap estimates from resampling "
        "whole indices with replacement within each length. Repeats and both arms stay together. "
        "These ranges describe sensitivity to the sampled questions. They do not cover machine drift, "
        "new repositories or real coding accuracy. Small shifts in either direction warrant more tests.",
        "",
        "| Functions | Indices | Repeats per index | Saving, s [95%] | Accuracy change, pp [95%] |",
        "|---:|---:|---:|---:|---:|",
    ]
    lines.extend(question_summary(sample, size) for size, sample in by_size.items())
    lines += [
        "",
        "On the longest files, the patch led by one correct response when counting all trials. "
        "Weighting each question equally reversed the sign of that small difference. "
        "The speed advantage persisted under both summaries.",
        "",
        "## Stability across server sessions",
        "",
        "Row ranges follow the recorded restart history. The archive has no per-trial timestamp. "
        "The middle session contains only 18 pairs, so its medians are especially sensitive to "
        "individual requests. Each session includes both layouts.",
        "",
        "| Session and rows | Functions | Pairs | Median seconds | Median paired saving, s | Exact answers | Lost / gained |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for session, start, end in SEGMENTS:
        for size, sample in by_size.items():
            segment = [r for r in sample if start <= r["line"] <= end]
            lines.append(f"| {session} {start}–{end} | {size} | {timing_summary(segment)}")
    lines += [
        "",
        "## Every pair with a failed answer",
        "",
        "Scoring trims whitespace and compares the entire answer with the expected integer. "
        "Reordering the ID also changes the model input, so these differences cannot isolate "
        "a cache arithmetic effect.",
        "",
        "| Source line | Functions | Index | Expected | Original | Patched |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        a, b = arms(row)
        if not (a["correct"] and b["correct"]):
            lines.append(f"| {row['line']} | {row['size']} | {row['index']} | {3 * row['index']} | "
                         f"{a['answer'].strip()} | {b['answer'].strip()} |")
    lines += [
        "",
        "## Verification",
        "",
        "Run `python3 analysis.py --check` to validate the source and compare this report with a fresh "
        "calculation. Run `python3 analysis.py` to rebuild it offline. The script checks pair completeness, "
        "unique request IDs, token counts, timings and all exact scores. It uses linear interpolation at "
        "rank (n − 1) × q for percentiles and a bootstrap seed of 3701 plus the file length in functions.",
        "",
        f"Source [layout.jsonl](../layout.jsonl) · SHA-256 `{DIGEST}`",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare against the saved report")
    args = parser.parse_args()
    rows = load_rows()
    content = render(rows)
    if args.check:
        if not REPORT.exists() or REPORT.read_text(encoding="utf-8") != content:
            raise SystemExit("Missing or stale report. Run python3 analysis.py to regenerate.")
        print(f"Verified {len(rows)} pairs and {REPORT.name}.")
    else:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(content, encoding="utf-8")
        print(f"Wrote {REPORT}.")


if __name__ == "__main__":
    main()
