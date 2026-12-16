"""Fresh, single-slot evaluations for the uncached answer investigation."""

import argparse
import hashlib
import json
import os
import random
import subprocess
from contextlib import contextmanager
from pathlib import Path

from checkpoint_bench import FLAGS, ROOT, ask, server
from cpu_sessions import digest
from flip_inputs import examples
from flip_request import run
from placement import BINARY as ORIGINAL
from report import require

BINARY = ROOT / ".work/flip-build/bin/llama-server"
POLICIES = ("stock", "extra", "shift32", "shift68")


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


@contextmanager
def environment(changes):
    keys = set(changes) | {k for k in os.environ if k.startswith("FLIP_")}
    previous = {key: os.environ.get(key) for key in keys}
    try:
        for key in keys:
            os.environ.pop(key, None)
        os.environ.update({k: str(v) for k, v in changes.items()})
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def prepare(output, binary, model, experiment):
    output.mkdir(parents=True, exist_ok=False)
    weights = json.loads((ROOT / "results/checkpoints/weights.json").read_text())
    require(model.name == weights[0]["file"], "Unexpected model name")
    for w in weights:
        require(digest(model.with_name(w["file"])) == w["sha256"], "Weight mismatch")
    config = {
        "experiment": experiment,
        "flags": FLAGS,
        "weights": weights,
        "gpu": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
        "hashes": {
            p.name: digest(p)
            for p in sorted(binary.parent.iterdir())
            if p.name
            in (
                "llama-server",
                "libllama-server-impl.so",
                "libllama.so",
                "libggml-cuda.so",
                "libggml-cpu.so",
            )
        },
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")


@contextmanager
def launch(binary, model, policy, log, flags=FLAGS, env=None):
    with (
        environment(env or {}),
        server(
            binary, model, "stock-512", log, flags=flags, policy_override=policy
        ) as (base, _),
    ):
        ask(base, "Return only the number 7.", False, log)
        yield base


def write(out, case, result, **meta):
    row = dict(meta, id=case["id"], sha256=fingerprint(case["prompt"]), **result)
    print(json.dumps(row), file=out, flush=True)
    print(case["id"], meta, result["answer"][:20], result["raw"], flush=True)


def diagnostics(args):
    prepare(args.output, args.binary, args.model, "inputs")
    with (args.output / "rows.jsonl").open("x") as out:
        for i, policy in enumerate(POLICIES):
            log = args.output / f"{policy}.log"
            with launch(args.binary, args.model, policy, log) as base:
                items = examples()
                write(
                    out,
                    items[0],
                    run(base, items[0]["prompt"], log, scores=False),
                    policy=policy,
                    scores=False,
                )
                random.Random(9745 + i).shuffle(items)
                for case in items:
                    write(
                        out,
                        case,
                        run(base, case["prompt"], log),
                        policy=policy,
                        scores=True,
                    )


def arguments(*, selectable=True):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    if selectable:
        parser.add_argument("--binary", type=Path, default=ORIGINAL)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    diagnostics(arguments())
