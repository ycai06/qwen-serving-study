"""Exploratory seven-request pilot with raw completions and newline stopping."""

import json
import os
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

MODEL = "qwen4-35b-a3b"
BASE = os.environ.get("QWEN_BASE", "http://127.0.0.1:8080").rstrip("/")
SOURCE = "\n".join(f"def item_{i}():\n    return {i * 3}" for i in range(96))
PREFIX = "Read this Python module. Return only the integer requested.\n" + SOURCE


def new_run(name):
    parent = Path(__file__).resolve().parents[1] / "runs"
    parent.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=f"legacy-{name}-", dir=parent))
    print(f"Writing to {folder}", flush=True)
    return folder


def check_router():
    with urlopen(BASE + "/v1/models", timeout=10) as response:
        models = json.load(response)["data"]
    if any(m["id"] != MODEL and m.get("status", {}).get("value") == "loaded" for m in models):
        raise SystemExit("Another model is loaded. Retry when the router is idle.")


def post(path, payload, timeout=90):
    start = time.monotonic()
    request = Request(BASE + path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        data = json.load(response)
    return data, time.monotonic() - start


def run(index, cache):
    prompt = f"{PREFIX}\nWhat does item_{index}() return?\nAnswer:"
    body = dict(model=MODEL, prompt=prompt, temperature=0, n_predict=8,
                stop=["\n"], cache_prompt=cache)
    data, elapsed = post("/completion", body, timeout=300)
    answer = data["content"].strip()
    return dict(index=index, cache=cache, seconds=elapsed, answer=answer,
                correct=answer == str(index * 3), timings=data["timings"])


def main():
    check_router()
    cases = [(1, False), (21, False), (22, True), (22, False),
             (21, True), (23, False), (23, True)]
    with (new_run("first") / "runs.jsonl").open("x", encoding="utf-8") as output:
        for index, cache in cases:
            row = run(index, cache)
            print(json.dumps(row), file=output, flush=True)
            print(index, cache, round(row["seconds"], 2), row["correct"], flush=True)


if __name__ == "__main__":
    main()
