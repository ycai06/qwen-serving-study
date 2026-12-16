"""Exercise the balanced CUDA patch study using one synthetic cycle."""

import unittest
from unittest.mock import patch

import flip_generalize_report as report


def cycle():
    for block, order in enumerate(report.ORDERS):
        tasks = report.schedule(block)
        for index in order:
            policy = report.POLICIES[int(index)]
            for key, kind, prompt, expected, reuse, _ in tasks:
                cached = 400 if reuse else 0
                total = 700 if kind in report.MODULES else 1381
                yield {
                    "block": block,
                    "policy": policy,
                    "id": key,
                    "kind": kind,
                    "expected": expected,
                    "answer": expected,
                    "reuse": reuse,
                    "sha256": report.fingerprint(prompt),
                    "prompt_n": total - cached,
                    "cache_n": cached,
                    "predicted_n": 4,
                    "finish": "stop",
                    "seconds": 1.0 if policy == "stock" else 0.9,
                }


class GeneralizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(cycle())

    def setUp(self):
        self.rows = [r.copy() for r in type(self).rows]

    def test_complete_cycle(self):
        blocks, cases, data = report.validate(self.rows)
        self.assertEqual(blocks, 4)
        self.assertEqual(len(cases), 64)
        self.assertEqual(len(data), 104)
        self.assertNotIn((0, "original"), cases)
        self.assertEqual(set(data[0, "original"]), set(report.POLICIES))

    def test_incomplete_cycle(self):
        for n in [0, 104, 312, 415]:
            with self.subTest(n=n), self.assertRaisesRegex(ValueError, "four-block"):
                report.validate(self.rows[:n])

    def test_stage_order(self):
        self.rows[17], self.rows[18] = self.rows[18], self.rows[17]
        with self.assertRaisesRegex(ValueError, "order"):
            report.validate(self.rows)

    def test_bad_row(self):
        for field, value in [
            ("block", 1),
            ("policy", "whole"),
            ("sha256", ""),
            ("expected", "wrong"),
            ("seconds", float("nan")),
            ("prompt_n", 1400),
            ("cache_n", 1),
            ("predicted_n", 17),
            ("reuse", True),
            ("finish", "error"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                report.validate([{**self.rows[0], field: value}, *self.rows[1:]])

    def test_cached_followup(self):
        follow = next(r for r in self.rows if r["reuse"])
        follow["cache_n"] = 399
        with self.assertRaisesRegex(ValueError, "lengths"):
            report.validate(self.rows)
        follow["cache_n"] = 0
        with self.assertRaisesRegex(ValueError, "reuse"):
            report.validate(self.rows)

    def test_paired_median(self):
        pairs = []
        for x, y in [(1, 2), (4, 1), (5, 10)]:
            pairs.append(
                (
                    {"seconds": x, "answer": "1", "expected": "1"},
                    {"seconds": y, "answer": "1", "expected": "1"},
                )
            )
        self.assertEqual(report.paired(pairs), (3, 0, 0, 0, 2000, -1000))

    def test_paired_tables_and_error_classes(self):
        blocks, cases, data = report.validate(self.rows)
        keys = [k for k, c in cases.items() if c["kind"] == "permuted-100"]
        a, b, c, d = keys[:4]
        data[a]["stock"]["answer"] = " " + cases[a]["target"] + " "
        data[b]["stock"]["answer"] = str(cases[b]["position"])
        data[c]["stock"]["answer"] = "wrong"
        data[d]["whole"]["answer"] = "wrong"
        data[0, "original"]["stock"]["answer"] = "59"
        data[0, "heapq-follow"]["stock"]["answer"] = "999"
        data[1, "heapq-control"]["stock"]["answer"] = "999"
        data[2, "heapq-control"]["stock"]["answer"] = "999"
        data[2, "heapq-follow"]["stock"]["answer"] = "888"
        with patch.object(report, "load", return_value=(blocks, cases, data)):
            text = report.summarize(report.ARCHIVE)
        for row in [
            "| All | whole | 63/64 | 3 | 1 | 900.0 | +100.0 |",
            "| permuted-100 | stock | 3 | 0 | 1 | 1 | 1 |",
            "| stock | 3/4 | 1 | 0 |",
            "| All | stock | 12/12 | 10/12 | 10/12 | 3 | 1 | 1 |",
            "| Cached | whole | 12/12 | 2 | 0 | 900.0 | +100.0 |",
        ]:
            self.assertIn(row, text)

    def test_shared_name_and_position(self):
        _, cases, data = report.validate(self.rows)
        key = next(k for k, c in cases.items() if c["kind"] == "ordered-100")
        data[key]["both"]["answer"] = cases[key]["target"]
        self.assertEqual(report.errors(cases, data, [key], "both"), [1, 0, 0, 0])
