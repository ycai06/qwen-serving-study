"""Collect one uncached answer and its first-token diagnostic on a private slot."""

import math
import re
import time

from checkpoint_bench import CREATED, RESTORED, post

TOP_K = 10
BATCH = re.compile(r"flip batch = (\d+)")
LOGITS = re.compile(r"flip logits one = (\S+) five = (\S+)")


def first_candidates(choice):
    try:
        candidates = choice["logprobs"]["content"][0]["top_logprobs"]
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Missing first-token log probabilities") from exc
    if not isinstance(candidates, list) or len(candidates) != TOP_K:
        raise ValueError(f"Expected {TOP_K} first-token candidates")
    top = []
    seen = set()
    previous = 0.0
    for candidate in candidates:
        if not isinstance(candidate, dict) or not candidate:
            raise ValueError("Invalid first-token candidate")
        token_id, token, value = (candidate.get(k) for k in ("id", "token", "logprob"))
        if (
            type(token_id) is not int
            or token_id < 0
            or token_id in seen
            or not isinstance(token, str)
            or type(value) not in (int, float)
            or not math.isfinite(value)
            or value > previous
            or value <= -3.4e38
        ):
            raise ValueError("Invalid or unordered first-token candidates")
        top.append({"id": token_id, "token": token, "logprob": float(value)})
        seen.add(token_id)
        previous = value
    return top


def run(base, prompt, log, *, scores=True, max_tokens=16):
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "seed": 123,
        "cache_prompt": False,
    }
    if scores:
        payload.update(
            logprobs=True,
            top_logprobs=TOP_K,
            post_sampling_probs=False,
            backend_sampling=False,
        )
    with log.open("rb") as stream:
        stream.seek(0, 2)
        start = time.perf_counter()
        response = post(base, "/v1/chat/completions", payload)
        seconds = time.perf_counter() - start
        trace = stream.read().decode(errors="replace")
    timing = response["timings"]
    restored = [int(p) for p in RESTORED.findall(trace)]
    if type(timing["cache_n"]) is not int or timing["cache_n"] != 0 or restored:
        raise ValueError("Uncached request reused state")
    if type(timing["prompt_n"]) is not int or timing["prompt_n"] <= 0:
        raise ValueError("Invalid prompt length")
    choice = response["choices"][0]
    answer = choice["message"]["content"]
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Expected a text answer")
    matches = LOGITS.findall(trace)
    raw = [float(x) for x in matches[0]] if matches else []
    if (
        trace.count("flip logits one = ") != len(matches)
        or len(matches) > 1
        or not all(map(math.isfinite, raw))
    ):
        raise ValueError("Invalid first-token logit trace")
    return {
        "answer": answer,
        "finish": choice["finish_reason"],
        "prompt_n": timing["prompt_n"],
        "cache_n": timing["cache_n"],
        "restored": restored,
        "created": [int(p) for p, _ in CREATED.findall(trace)],
        "seconds": seconds,
        "top": first_candidates(choice) if scores else [],
        "batches": [int(n) for n in BATCH.findall(trace)],
        "raw": raw,
    }
