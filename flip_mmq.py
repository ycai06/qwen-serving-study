"""Isolate the first projection's CUDA tile geometry on the selected prompt."""

import argparse
import hashlib
import re
from pathlib import Path

from flip_bench import ROOT, examples, launch, prepare, run, write
from report import require

BINARY = ROOT / ".work/mmq-build/bin/llama-server"
WEIGHT = "blk.0.ssm_out.weight"
SHAPES = {
    "final_output-0": 4096,
    "linear_attn_out-0": 2048,
    "l_last-0": 8192,
    "attn_output-0": 4096,
}
TRACE = re.compile(
    r"flip mmq blk\.0\.ssm_out\.weight cols=(\d+) J=(\d+) I=(\d+) tiles=(\d+) default=(\d+) blocks=(\d+)"
)


def conditions():
    for policy, cols in [("stock", 512), ("extra", 448)]:
        for name, opts in [
            ("baseline", {}),
            ("width112", {"FLIP_WIDTH": 112}),
            ("width128", {"FLIP_WIDTH": 128}),
            ("one-tile", {"FLIP_MMQ": WEIGHT}),
            ("one-tile112", {"FLIP_WIDTH": 112, "FLIP_MMQ": WEIGHT}),
            ("one-tile128", {"FLIP_WIDTH": 128, "FLIP_MMQ": WEIGHT}),
            ("dense", {"FLIP_MMQ": "dense"}),
            ("all", {"FLIP_MMQ": "all"}),
        ]:
            yield (
                policy,
                name,
                (
                    {"FLIP_COLUMNS": cols, **opts}
                    if name not in ("dense", "all")
                    else opts
                ),
            )


def collect(args):
    prepare(args.output, BINARY, args.model, "mmq")
    case = examples()[0]
    with (args.output / "rows.jsonl").open("x") as out:
        for policy, name, opts in conditions():
            for capture in (False, True):
                key = f"{policy}-{name}-{int(capture)}"
                log = args.output / (key + ".log")
                env = dict(FLIP_TRACE_MMQ=1, FLIP_NO_WRITE=1, **opts)
                if capture:
                    work = args.output / key
                    work.mkdir()
                    env["FLIP_DIR"] = work.resolve()
                    (work / "select").touch()
                    for tensor in SHAPES:
                        (work / (tensor + ".capture")).touch()
                with launch(BINARY, args.model, policy, log, env=env) as base:
                    if capture:
                        (work / "armed").touch()
                    offset = log.stat().st_size
                    result = run(base, case["prompt"], log, scores=False)
                    if capture:
                        (work / "armed").unlink()
                    trace = log.read_bytes()[offset:].decode(errors="replace")
                    shapes = [list(map(int, m)) for m in TRACE.findall(trace)]
                    hashes = {}
                    if capture:
                        for tensor, width in SHAPES.items():
                            file = work / (tensor + ".bin")
                            if file.exists():
                                buf = file.read_bytes()[: 1381 * width * 4]
                                require(len(buf) == 1381 * width * 4, "Short dump")
                                hashes[tensor] = hashlib.sha256(buf).hexdigest()
                    write(
                        out,
                        case,
                        result,
                        policy=policy,
                        name=name,
                        capture=capture,
                        shapes=shapes,
                        hashes=hashes,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    collect(parser.parse_args())
