"""Compare unset, disabled and enabled states of the standalone CUDA flag."""

import argparse
import json
import math
import os
from pathlib import Path

from flip_bench import ROOT, examples, fingerprint, launch, prepare, run, write
from flip_bisect_report import digit_scores, load_config
from flip_generalize import BINARY
from report import require

FLAG = "GGML_CUDA_MMQ_NO_SPLIT_K"
ARCHIVE = ROOT / "results/flip/flag"
ORDER = ("unset", "0", "1", "1", "0", "unset")


def collect(args):
    prepare(args.output, BINARY, args.model, "flag")
    case = examples()[0]
    os.environ.pop(FLAG, None)
    with (args.output / "rows.jsonl").open("x") as out:
        for index, setting in enumerate(ORDER):
            log = args.output / f"{index}.log"
            with launch(
                BINARY,
                args.model,
                "stock",
                log,
                env={} if setting == "unset" else {FLAG: setting},
            ) as base:
                for scores in (False, True):
                    write(
                        out,
                        case,
                        run(base, case["prompt"], log, scores=scores),
                        setting=setting,
                        scores=scores,
                    )


def check(path):
    load_config(path, "flag")
    archived = path.resolve() == ARCHIVE.resolve()
    case = examples()[0]
    rows = [json.loads(line) for line in (path / "rows.jsonl").read_text().splitlines()]
    require(len(rows) == 12, "Incomplete toggle test")
    for i, setting in enumerate(ORDER):
        plain, scored = rows[2 * i : 2 * i + 2]
        for row, scores in [(plain, False), (scored, True)]:
            require(
                row["id"] == case["id"]
                and row["scores"] is scores
                and row["setting"] == setting
                and row["sha256"] == fingerprint(case["prompt"]),
                "Toggle trial drift",
            )
            require(
                type(row["cache_n"]) is int
                and row["cache_n"] == 0
                and row["restored"] == []
                and row["prompt_n"] == 1381,
                "Unexpected prompt reuse",
            )
            require(
                row["created"] == [13, 865, 1377]
                and row["raw"] == row["batches"] == [],
                "Wrong stock checkpoint trace",
            )
            require(
                row["finish"] in ("stop", "length")
                and isinstance(row["answer"], str)
                and row["answer"].strip()
                and type(row["seconds"]) in (int, float)
                and math.isfinite(row["seconds"])
                and row["seconds"] > 0,
                "Invalid toggle completion",
            )
        require(plain["top"] == [], "Unexpected plain scores")
        probs = digit_scores(scored)
        first = scored["top"][0]["token"]
        require(first and scored["answer"].startswith(first), "Unexpected first token")
        gap = "unavailable"
        if 16 in probs and 20 in probs:
            gap = f"{probs[16] - probs[20]:+.5f}"
        print(setting, plain["answer"], scored["answer"], gap)
        if archived:
            require(
                gap != "unavailable" and plain["finish"] == scored["finish"] == "stop",
                "Incomplete published toggle trial",
            )
            require(
                plain["answer"]
                == scored["answer"]
                == ("100" if setting == "1" else "59"),
                "Published toggle answer changed",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check(ARCHIVE)
    elif args.model and args.output:
        collect(args)
        check(args.output)
    else:
        parser.error("Provide --check or both --model and --output")
