"""Verify that changes to replay conditions and host counters are detected."""

import json
import unittest
from copy import deepcopy

import flip_fusion_report as report


class FusionReportTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            json.loads(line)
            for line in (report.ARCHIVE / "rows.jsonl").read_text().splitlines()
        ]

    def test_full_probe(self):
        ops, groups = report.validate_rows(self.rows)
        self.assertEqual((len(self.rows), len(ops), len(groups)), (40, 10, 20))
        self.assertEqual(ops[:2], ["baseline", "ALL"])
        self.assertIn("ADD", groups["MUL", "stock"]["counters"])
        self.assertNotIn("ADD", groups["baseline", "stock"]["counters"])

    def test_schedule(self):
        for rows in (
            self.rows[:-1],
            self.rows + self.rows[:1],
            self.rows[:4] + self.rows[8:],
            self.rows[::-1],
        ):
            with self.assertRaises(ValueError):
                report.validate_rows(rows)

    def test_fresh_request_and_first_digit(self):
        for field, value in [
            ("sha256", "wrong"),
            ("cache_n", 13),
            ("restored", [865]),
            ("created", [13]),
            ("prompt_n", 1380),
            ("batches", [13, 852, 448, 64, 4, 1, 1]),
            ("raw", [0.0, float("nan")]),
            ("raw", [5.0, 2.0]),
            ("raw", [1.0, 1.0]),
            ("top", [{}]),
            ("repeat", False),
            ("answer", "100"),
            ("finish", "length"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                report.validate_rows([{**self.rows[0], field: value}, *self.rows[1:]])

    def test_dispatch_counters(self):
        for op, counters in [
            ("baseline", {"MUL": [1, 0]}),
            ("baseline", {"MUL": [0, -1]}),
            ("ALL", {"MUL": [1, 1]}),
            ("ALL", {}),
            ("ALL", {"MUL": [True, 0]}),
            ("MUL", {"ADD": [0, 5]}),
            ("MUL", {"MUL": [4, 0], "ADD": [2, 0]}),
            ("MUL", {"MUL": [0, 2], "ADD": [0, 5]}),
        ]:
            with self.subTest(op=op, counters=counters), self.assertRaises(ValueError):
                report.validate_counters(counters, op)

    def test_repeated_process_evidence(self):
        rows = deepcopy(self.rows)
        rows[1]["counters"]["MUL"][1] += 1
        with self.assertRaisesRegex(ValueError, "counters disagree"):
            report.validate_rows(rows)
        self.rows[1]["raw"][1] += 0.1
        with self.assertRaisesRegex(ValueError, "logits differ"):
            report.validate_rows(self.rows)
