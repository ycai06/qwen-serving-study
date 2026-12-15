"""Run matched, sequential trials on a private llama.cpp process on Linux."""

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from workloads import ARMS, schedule, tasks

ROOT = Path(__file__).resolve().parent
FLAGS = """--fit off --n-gpu-layers 99 --n-cpu-moe 27 --ctx-size 4096
--cache-type-k q8_0 --cache-type-v q8_0 --parallel 1 --flash-attn on
--cache-ram 0 --batch-size 2048 --reasoning off --threads 10 --threads-batch 12
--verbosity 4 --no-webui --log-colors off""".split()
RESTORED = re.compile(r"restored context checkpoint .*?n_past = (\d+)")
CREATED = re.compile(r"created context checkpoint .*?n_tokens = (\d+), size = ([\d.]+) MiB")


def post(base, endpoint, payload):
    req = Request(
        base + endpoint, json.dumps(payload).encode(), {"Content-Type": "application/json"}
    )
    with urlopen(req, timeout=90) as response:
        return json.load(response)


@contextmanager
def server(binary, model, arm, log, *, flags=FLAGS, policy_override=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    ubatch, policy = ARMS[arm]
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    env["QWEN_TAIL_POLICY"] = policy_override or policy
    args = [
        str(binary),
        "--model",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ubatch-size",
        str(ubatch),
        *flags,
    ]
    with log.open("wb") as stream:
        proc = subprocess.Popen(args, env=env, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 150
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    with urlopen(base + "/health", timeout=2) as response:
                        if json.load(response)["status"] == "ok":
                            break
                except (URLError, TimeoutError):
                    pass
                time.sleep(0.3)
            else:
                raise RuntimeError(f"Server unavailable, inspect {log}")
            yield base, proc.pid
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def ask(base, prompt, reuse, log, *, grammar=None):
    offset = log.stat().st_size
    start = time.perf_counter()
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 16,
        "seed": 123,
        "cache_prompt": reuse,
    }
    if grammar is not None:
        payload["grammar"] = grammar
    result = post(base, "/v1/chat/completions", payload)
    seconds = time.perf_counter() - start
    with log.open("rb") as stream:
        stream.seek(offset)
        trace = stream.read().decode(errors="replace")
    timing = result["timings"]
    matches = re.findall(r"study shared prefix = (\d+)", trace)
    if reuse and len(matches) != 1:
        raise ValueError("Expected one shared-prefix trace. Use the instrumented build.")
    trace_data = {
        "shared": int(matches[0]) if matches else 0,
        "restored": [int(n) for n in RESTORED.findall(trace)],
        "created": [[int(n), float(mib)] for n, mib in CREATED.findall(trace)],
    }
    if trace_data["restored"] and trace_data["restored"][-1] != timing["cache_n"]:
        raise ValueError("Restored prefix and server token count disagree")
    choice = result["choices"][0]
    return dict(
        answer=choice["message"]["content"] or "",
        finish=choice["finish_reason"],
        seconds=seconds,
        timings=timing,
        trace=trace_data,
    )


def memory(pid):
    status = Path(f"/proc/{pid}/status").read_text()
    rss = int(re.search(r"VmHWM:\s+(\d+)", status)[1]) / 1024
    result = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    )
    gpu = sum(
        int(mib)
        for row in result.splitlines()
        for p, mib in [row.split(",")]
        if p.strip() == str(pid)
    )
    return dict(process_rss_high_water_mib=rss, gpu_snapshot_mib=gpu or None)


def collect(args):
    if not args.model.is_file() or not args.binary.is_file():
        raise FileNotFoundError("Pass the first GGUF shard and the built server")
    args.output.mkdir(parents=True, exist_ok=False)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    meta = dict(
        gpu=gpu,
        flags=FLAGS,
        arms=ARMS,
        schedule=list(schedule()),
        model=args.model.name,
        patch_sha256=hashlib.sha256((ROOT / "patches/short-tail.patch").read_bytes()).hexdigest(),
    )
    (args.output / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (args.output / "trials.jsonl").open("x") as output:
        for block, arm in schedule():
            log = args.output / f"{block}-{arm}.log"
            print(f"Block {block} • {arm}", flush=True)
            with server(args.binary, args.model, arm, log) as (base, pid):
                ask(base, "Return only the number 7.", False, log)
                for case in tasks(block):
                    prime = ask(base, case["prime"], False, log)
                    follow = ask(base, case["follow"], True, log)
                    if prime["timings"]["cache_n"]:
                        raise ValueError("Prime reused a previous request")
                    # Same final prompt without reuse checks edit correctness.
                    control = None
                    if case["kind"] in {"medium", "edit"}:
                        control = ask(base, case["follow"], False, log)
                        if control["timings"]["cache_n"]:
                            raise ValueError("Uncached reference reused tokens")
                    row = dict(
                        block=block,
                        arm=arm,
                        id=case["id"],
                        kind=case["kind"],
                        expected=case["expected"],
                        prime_expected=case["prime_expected"],
                        input_sha256=hashlib.sha256(
                            json.dumps(case, sort_keys=True).encode()
                        ).hexdigest(),
                        prime=prime,
                        follow=follow,
                        control=control,
                        **memory(pid),
                    )
                    print(json.dumps(row), file=output, flush=True)
                    print(
                        case["id"],
                        follow["timings"]["prompt_n"],
                        follow["trace"]["restored"],
                        round(follow["seconds"], 3),
                        flush=True,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / ".work/build/bin/llama-server")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    collect(parser.parse_args())
