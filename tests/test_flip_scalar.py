"""Validate scalar interventions against the archived schedule without inference."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import flip_scalar as scalar


class ScalarReportTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            json.loads(line)
            for line in (scalar.ARCHIVE / "rows.jsonl").read_text().splitlines()
        ]

    def test_published_report(self):
        self.assertEqual(scalar.summarize(scalar.ARCHIVE), scalar.REPORT.read_text())

    def test_config_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            config = json.loads((scalar.ARCHIVE / "config.json").read_text())
            config["experiment"] = "flag"
            (path / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "Wrong experiment"):
                scalar.summarize(path)

    def test_schedule_and_request(self):
        with self.assertRaisesRegex(ValueError, "schedule"):
            scalar.validate(self.rows[:-1])
        for key, value in [
            ("channel", 8),
            ("step", True),
            ("id", "other"),
            ("sha256", "bad"),
            ("cache_n", False),
            ("restored", [13]),
            ("created", [13, 865]),
            ("batches", [1381]),
            ("raw", [1, 2]),
            ("finish", "length"),
            ("seconds", float("nan")),
            ("answer", "59"),
        ]:
            with self.subTest(key=key):
                rows = deepcopy(self.rows)
                rows[2][key] = value
                with self.assertRaises(ValueError):
                    scalar.validate(rows)

    def test_bad_score_and_repeat(self):
        self.rows[-1]["top"][0]["id"] = 20
        with self.assertRaises(ValueError):
            scalar.validate(self.rows)
        self.rows[-1]["top"][0]["id"] = 16
        self.rows[-1]["answer"] = "101"
        scalar.validate(self.rows)
        with self.assertRaisesRegex(ValueError, "repeat"):
            scalar.validate(self.rows, published=True)

    def test_signed_float_steps(self):
        # A step toward +infinity reduces the unsigned bits of a negative float.
        negative = self.rows[15]["values"]
        self.assertLess(negative[0], 0)
        for i, values in [
            (0, [1, 1]),
            (3, []),
            (3, [1.35324788, 1.353248]),
            (3, [1.35324788, float("inf")]),
            (3, [1, 1.00000024]),
            (15, negative[::-1]),
        ]:
            with self.subTest(trial=i, values=values):
                rows = deepcopy(self.rows)
                rows[i]["values"] = values
                with self.assertRaises(ValueError):
                    scalar.validate(rows)
