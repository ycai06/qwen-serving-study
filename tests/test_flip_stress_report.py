"""Synthetic schedule stress tests. No new model requests are needed."""

import unittest
from unittest.mock import patch

import flip_stress_report as report


def synthetic():
    for block, split, policy, case in report.schedule():
        batches = (
            [13, 852, 512, 4] if split is None else [13, 852, 516 - split, split - 4, 4]
        )
        yield {
            "id": case["id"],
            "expected": case["expected"],
            "target": case["target"],
            "sha256": report.fingerprint(case["prompt"]),
            "block": block,
            "policy": policy,
            "split": split,
            "answer": "100",
            "finish": "stop",
            "seconds": 2.0,
            "cache_n": 0,
            "prompt_n": 1381,
            "created": [],
            "restored": [],
            "scores": False,
            "top": [],
            "batches": [*batches, 1, 1, 1],
            "raw": [25.0, 24.0],
            "gap": 1.0,
        }


class StressReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(synthetic())

    def test_complete_sweep(self):
        data = report.validate(self.rows)
        self.assertEqual(len(data), 720)
        self.assertEqual(
            data["original", "stock", 68]["batches"][:5], [13, 852, 448, 64, 4]
        )
        self.assertEqual(report.metrics(data, ["original"], "both"), (45, 0, 0, 0, {}))

    def test_missing_extra_and_wrong_order(self):
        for rows in (
            self.rows[:-1],
            self.rows + self.rows[:1],
            [self.rows[1], self.rows[0], *self.rows[2:]],
        ):
            with self.subTest(size=len(rows)), self.assertRaises(ValueError):
                report.validate(rows)

    def test_invalid_record(self):
        for key, value in [
            ("gap", 0),
            ("raw", [float("inf"), 24.0]),
            ("scores", True),
            ("cache_n", 1),
            ("answer", "59"),
            ("expected", "59"),
            ("target", "41"),
            ("sha256", "bad"),
            ("created", [13]),
            ("split", 68),
            ("batches", [13, 852, 448, 64, 4, 1, 1, 1]),
            ("batches", [13, 852, 512, 4, 2]),
            ("seconds", 0),
            ("finish", "error"),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                report.validate([{**self.rows[0], key: value}, *self.rows[1:]])

    def test_reference_controls_and_full_answers(self):
        data = report.validate([r.copy() for r in self.rows])
        saved = report.controls.load(report.controls.ARCHIVE)
        for split in report.SPLITS:
            key = "no-write" if split is None else f"split-{split}"
            _, gap, answer, _ = saved[key, "stock", False]
            data["original", "stock", split].update(answer=answer, gap=gap)
        # A correct first digit alone cannot imply a correct full answer.
        data["original", "whole", 68].update(answer="101", gap=0.5)
        self.assertEqual(
            report.metrics(data, ["original"], "whole"), (44, 7, 1, 1, {"101": 1})
        )
        with patch.object(report, "load", return_value=data):
            text = report.summarize(report.ARCHIVE)
        self.assertIn("| original | whole | 1/44 | 44/45 | 7 | 1 | 101 (1) |", text)
        self.assertIn("| whole | +0.50000 | 68 | +1.00000 |", text)
        self.assertIn("matched 45/45 full answers and 45/45 recorded digit gaps", text)
