"""Exercise the full swap schedule using synthetic records in temporary storage."""

import json
import tempfile
import unittest
from pathlib import Path

from checkpoint_bench import FLAGS, ROOT
from flip_bench import fingerprint
from flip_inputs import examples
from flip_patch_report import BATCHES, load, ranges, schedule, summarize, validate_row


def sample(expected, case, answer="5"):
    policy, kind, region, keys = expected
    digits = [5, 1] if answer == "5" else [1, 5]
    digits += [n for n in range(10) if n not in digits]
    return {
        "policy": policy,
        "kind": kind,
        "region": region,
        "keys": keys,
        "id": case["id"],
        "sha256": fingerprint(case["prompt"]),
        "prompt_n": 1381,
        "cache_n": 0,
        "restored": [],
        "created": [],
        "finish": "length",
        "seconds": 1.0,
        "answer": answer,
        "batches": BATCHES[policy].copy(),
        "raw": [21.0, 22.0] if answer == "5" else [22.0, 21.0],
        "top": [
            {"id": 15 + d, "token": str(d), "logprob": -0.5 - i}
            for i, d in enumerate(digits)
        ],
    }


class SwapReportTests(unittest.TestCase):
    def setUp(self):
        self.case = examples()[0]
        self.expected = next(schedule())

    def test_validate_input_and_trace(self):
        for field, value in [
            ("sha256", "bad"),
            ("id", "rename"),
            ("keys", [["l_last", 0]]),
            ("kind", "self"),
            ("region", "body"),
            ("policy", "extra"),
            ("batches", [1381]),
            ("prompt_n", 1380),
            ("restored", [13]),
            ("created", [13]),
            ("cache_n", 13),
            ("finish", "stop"),
            ("answer", "59"),
            ("raw", [21, 25]),
            ("raw", [float("nan"), 22]),
        ]:
            row = sample(self.expected, self.case)
            row[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_row(row, self.expected, self.case)

    def test_digit_id_mismatch(self):
        row = sample(self.expected, self.case)
        row["top"][1]["token"] = "2"
        with self.assertRaisesRegex(ValueError, "Digit ID"):
            validate_row(row, self.expected, self.case)

    def test_digit_absent_from_top_ten_bounds_gap(self):
        row = sample(self.expected, self.case)
        row["top"][1] = {"id": 44, "token": "foo", "logprob": -1.5}
        with self.assertRaisesRegex(ValueError, "Missing 1"):
            validate_row(row, self.expected, self.case)
        row["raw"] = [10, 22]
        validate_row(row, self.expected, self.case)

    def test_compress_noncontiguous_changes(self):
        self.assertEqual(ranges([0, 1, 3, 6, 7, 8, 38]), "0–1, 3, 6–8, 38")

    def test_schedule_and_render(self):
        hashes = {
            name: "a" * 64
            for name in (
                "llama-server",
                "libllama-server-impl.so",
                "libllama.so",
                "libggml-cpu.so",
                "libggml-cuda.so",
            )
        }
        config = {
            "flags": FLAGS,
            "experiment": "interventions",
            "hashes": hashes,
            "weights": json.loads(
                (ROOT / "results/checkpoints/weights.json").read_text()
            ),
        }
        lines = []
        for expected in schedule():
            policy, kind, region, keys = expected
            one = policy == "extra"
            if region == "all" and kind == "swap" and keys[0][1] in (0, 1, 3):
                one = not one
            if kind == "router" and region == "last" and len(keys) == 39:
                one = not one
            lines.append(
                json.dumps(sample(expected, self.case, "1" if one else "5")) + "\n"
            )
        self.assertEqual(len(lines), 688)
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            (directory / "config.json").write_text(json.dumps(config))
            path = directory / "rows.jsonl"
            path.write_text("".join(lines))
            report = summarize(directory)
            self.assertIn("stock | all (0–1380) | 3/39", report)
            self.assertIn("`1` at 0–1, 3", report)
            self.assertIn("`5` at 0–1, 3", report)
            self.assertIn("extra | last (1380) | **5** (-1.000)", report)
            self.assertIn(
                "stock | 13 + 852 + 512 + 4 | 5 | -1.0000 | 5 | -1.0000 | yes", report
            )
            for bad in (
                lines[:-1],
                lines + [lines[0]],
                [lines[1], lines[0], *lines[2:]],
            ):
                path.write_text("".join(bad))
                with self.assertRaises(ValueError):
                    load(directory)
