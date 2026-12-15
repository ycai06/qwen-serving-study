"""Validate the answer-flip request without launching a server."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from flip_request import run

TRACE = """slot created context checkpoint 1 of 32 (n_tokens = 13, size = 63.094 MiB)
flip batch = 13
flip batch = 852
slot created context checkpoint 2 of 32 (n_tokens = 865, size = 63.094 MiB)
flip batch = 516
flip logits one = -1.25e+00 five = 2.5
"""


class TestFlipRequest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log = Path(directory.name) / "server.log"
        self.log.write_text(TRACE + "restored context checkpoint n_past = 13\n")
        self.candidates = [
            {"id": 16 + i, "token": str(i + 1), "logprob": -0.5 - i, "bytes": [49 + i]}
            for i in range(10)
        ]
        self.choice = {
            "message": {"content": "100"},
            "finish_reason": "stop",
            "logprobs": {"content": [{"top_logprobs": self.candidates}, {}]},
        }
        self.timing = {"cache_n": 0, "prompt_n": 1381}

    def request(self, trace="", *, scores=True):
        def post(base, endpoint, payload):
            self.assertEqual((base, endpoint), ("local", "/v1/chat/completions"))
            self.payload = payload
            with self.log.open("a") as stream:
                stream.write(trace)
            return {"choices": [self.choice], "timings": self.timing}

        with patch("flip_request.post", post):
            return run("local", "prompt", self.log, scores=scores)

    def test_first_token_and_fresh_log_only(self):
        result = self.request(TRACE)
        json.dumps(result, allow_nan=False)
        self.assertEqual((result["answer"], result["finish"]), ("100", "stop"))
        self.assertEqual(result["created"], [13, 865])
        self.assertEqual(result["restored"], [])
        self.assertEqual(result["batches"], [13, 852, 516])
        self.assertEqual(result["raw"], [-1.25, 2.5])
        self.assertEqual(len(result["top"]), 10)
        self.assertEqual(result["top"][0], {"id": 16, "token": "1", "logprob": -0.5})
        self.assertTrue(self.payload["logprobs"])
        self.assertEqual(self.payload["top_logprobs"], 10)
        self.assertFalse(self.payload["post_sampling_probs"])
        self.assertFalse(self.payload["backend_sampling"])

    def test_unscored_uses_original_payload(self):
        del self.choice["logprobs"]
        result = self.request(scores=False)
        self.assertEqual(
            self.payload,
            {
                "messages": [{"role": "user", "content": "prompt"}],
                "seed": 123,
                "temperature": 0,
                "max_tokens": 16,
                "cache_prompt": False,
            },
        )
        for key in ("raw", "batches", "top", "restored", "created"):
            self.assertEqual(result[key], [])
        self.assertEqual(self.request(TRACE, scores=False)["raw"], [-1.25, 2.5])

    def test_reject_reuse_by_trace_or_counters(self):
        with self.assertRaisesRegex(ValueError, "reused state"):
            self.request("restored context checkpoint x n_past = 13\n")
        self.timing["cache_n"] = 13
        with self.assertRaisesRegex(ValueError, "reused state"):
            self.request()

    def test_reject_missing_or_incomplete_candidates(self):
        self.candidates.pop()
        with self.assertRaises(ValueError):
            self.request()
        del self.choice["logprobs"]
        with self.assertRaises(ValueError):
            self.request()

    def test_reject_malformed_candidates(self):
        for bad in (
            {"id": 16},
            {"token": None},
            {"logprob": float("nan")},
            {"logprob": -0.01},
            {"logprob": -3.4028235e38},
        ):
            with (
                self.subTest(bad=bad),
                patch.dict(self.candidates[-1], bad),
                self.assertRaises(ValueError),
            ):
                self.request()

    def test_reject_ambiguous_or_invalid_raw_logits(self):
        for bad in (
            TRACE + TRACE,
            "flip logits one = nan five = 1\n",
            "flip logits one = 1\n",
        ):
            with self.subTest(trace=bad), self.assertRaises(ValueError):
                self.request(bad)
