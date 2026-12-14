"""Matched CPU or hybrid crossover study. Each block runs both policies on six sessions."""

import argparse
import hashlib
import json
import os
import random
import time
import subprocess
from pathlib import Path

from checkpoint_bench import FLAGS, ROOT, ask, server

POLICIES = ("stock-512", "extra-512")
SIZES = (32, 48, 96)
MODES = ("lookup", "mixed")
CPU_FLAGS = FLAGS.copy()
for flag in ("--n-gpu-layers", "--n-cpu-moe"):
    CPU_FLAGS[CPU_FLAGS.index(flag) + 1] = "0"
CPU_FLAGS.extend(["--device", "none"])


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cases(block):
    order = [(size, mode) for size in SIZES for mode in MODES]
    random.Random(83170 + block // 2).shuffle(order)
    return order


def prompts(block, size, mode):
    rng = random.Random(379030 + 1000 * (block // 2) + size)
    values = rng.sample(range(100, 1000), size + 2)
    targets = rng.sample(
        [i for i in range(10, size) if i not in (size // 2, size - 2)], 7
    )
    targets[2] = size // 2
    targets[4] = size - 2
    for turn, index in enumerate(targets):
        edit = mode == "mixed" and turn in (3, 5)
        if edit:
            index = targets[turn - 1]
            values[index] = values[size + (turn - 3) // 2]
        source = "\n".join(
            f"def item_{i}():\n    return {v}" for i, v in enumerate(values[:size])
        )
        prompt = (
            "Read the Python source. Return only the integer from the requested function.\n"
            + source
            + f"\nWhat does item_{index}() return?"
        )
        yield prompt, str(values[index]), edit


def collect(args):
    flags = FLAGS if args.hybrid else CPU_FLAGS
    if not args.hybrid:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((ROOT / "results/checkpoints/weights.json").read_text())
    if args.model.name != manifest[0]["file"]:
        raise ValueError("Expected first shard in the published model manifest")
    for shard in manifest:
        if digest(args.model.with_name(shard["file"])) != shard["sha256"]:
            raise ValueError("Weight digest mismatch")
    config = {
        "flags": flags,
        "weights": manifest,
        "binary_sha256": digest(args.binary),
        "patch_sha256": digest(ROOT / "patches/short-tail.patch"),
        "cpu": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "start_utc": int(time.time()),
    }
    if args.hybrid:
        config["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    with (args.output / "sessions.jsonl").open("x") as out:
        for block in range(args.blocks):
            for arm in POLICIES[:: 1 if block % 2 == 0 else -1]:
                log = args.output / f"{block}-{arm}.log"
                with server(args.binary, args.model, arm, log, flags=flags) as (
                    base,
                    _,
                ):
                    ask(base, "Return only the number 7.", False, log)
                    for size, mode in cases(block):
                        turns = []
                        for i, (prompt, expected, edit) in enumerate(
                            prompts(block, size, mode)
                        ):
                            if time.time() >= args.until:
                                return
                            response = ask(base, prompt, i > 0, log)
                            turns.append(
                                dict(
                                    response,
                                    expected=expected,
                                    edit=edit,
                                    sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                                )
                            )
                        row = {
                            "block": block,
                            "arm": arm,
                            "size": size,
                            "mode": mode,
                            "turns": turns,
                        }
                        print(json.dumps(row), file=out, flush=True)
                        print(
                            time.strftime("%T"),
                            block,
                            arm,
                            size,
                            mode,
                            round(sum(t["seconds"] for t in turns), 2),
                            flush=True,
                        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary", type=Path, default=ROOT / ".work/build/bin/llama-server"
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hybrid", action="store_true", help="Use the original CUDA and CPU expert split")
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument(
        "--until",
        type=int,
        default=float("inf"),
        help="Unix time to stop starting requests",
    )
    collect(parser.parse_args())
