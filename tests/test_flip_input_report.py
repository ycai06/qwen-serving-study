"""Offline coverage for scoring flags, first-digit rankings and the full grid."""

import json
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import flip_input_report as report


def fixture(policy, scores, case):
    answer = case["expected"]
    tokens = [answer[0], *(str(i) for i in range(10) if str(i) != answer[0])]
    top = [
        {"id": 15 + int(token), "token": token, "logprob": -1.0 - i}
        for i, token in enumerate(tokens)
    ]
    return {
        "policy": policy,
        "scores": scores,
        "id": case["id"],
        "sha256": report.fingerprint(case["prompt"]),
        "prompt_n": 1381,
        "cache_n": 0,
        "restored": [],
        "created": report.POSITIONS[policy].copy(),
        "answer": answer,
        "finish": "stop",
        "seconds": 1.0,
        "top": top if scores else [],
    }


class FlipInputReportTests(unittest.TestCase):
    def setUp(self):
        self.schedule = list(report.schedule())
        self.rows = [fixture(*task) for task in self.schedule]

    def test_full_grid(self):
        self.assertEqual(len(self.rows), 100)
        scored = [(r["policy"], r["id"]) for r in self.rows if r["scores"]]
        self.assertEqual(len(set(scored)), 96)
        self.assertEqual(
            [r["id"] for r in self.rows if not r["scores"]], ["original"] * 4
        )
        for r, task in zip(self.rows, self.schedule, strict=True):
            report.validate_row(r, *task)

    def test_scoring_mode_and_fresh_request(self):
        for key, incorrect in [
            ("id", "unrecognized"),
            ("sha256", "wrong"),
            ("policy", "extra"),
            ("scores", False),
            ("created", [13, 865]),
            ("restored", [13]),
            ("cache_n", 13),
            ("prompt_n", 1380),
            ("seconds", float("nan")),
            ("top", []),
            ("answer", "wrong"),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                report.validate_row({**self.rows[1], key: incorrect}, *self.schedule[1])
        self.rows[0]["top"] = self.rows[1]["top"]
        with self.assertRaises(ValueError):
            report.validate_row(self.rows[0], *self.schedule[0])

    def test_token_validation(self):
        self.rows[1]["top"][0]["token"] = "0"
        with self.assertRaisesRegex(ValueError, "Digit token mismatch"):
            report.validate_row(self.rows[1], *self.schedule[1])
        self.rows[2]["top"][2]["logprob"] = float("-inf")
        with self.assertRaises(ValueError):
            report.validate_row(self.rows[2], *self.schedule[2])

    def test_gap_and_missing_candidate(self):
        row = fixture(*self.schedule[0])
        row["top"] = [
            {"token": "5", "logprob": -0.2},
            {"token": "1", "logprob": -1.8},
        ]
        self.assertEqual(report.rank(row, "1"), "2")
        self.assertEqual(report.margin(row), "-1.600")
        row["top"].pop()
        self.assertEqual(report.rank(row, "1"), ">10")
        self.assertEqual(report.margin(row), "—")

    def render(self, rows):
        # Patch the input streams instead of touching either archive.
        lines = StringIO("".join(json.dumps(r) + "\n" for r in rows))
        with (
            patch.object(Path, "open", side_effect=[StringIO("{}"), lines]),
            patch.object(report, "validate_config"),
        ):
            return report.summarize(Path("mock-run"))

    def test_grid_and_independent_unscored_answer(self):
        self.rows[0]["answer"] = "59"
        text = self.render(self.rows)
        self.assertIn("| stock | 59 | 100 | 1 | 6 | +5.000 |", text)
        self.assertIn("| Rename | `item_41` | 59 |", text)
        self.assertIn("| Move | `item_59` | 27 |", text)
        self.assertEqual(text.count("| Selected |"), 12)
        self.assertEqual(text.count("| Replica |"), 12)

    def test_missing_duplicate_or_out_of_order_row(self):
        for records in [
            self.rows[:-1],
            self.rows + self.rows[-1:],
            [self.rows[0], self.rows[2], self.rows[1], *self.rows[3:]],
        ]:
            with self.assertRaises(ValueError):
                self.render(records)
