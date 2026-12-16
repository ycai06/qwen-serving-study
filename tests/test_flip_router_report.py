"""Reject malformed rank pairs, mismatched controls and incomplete swap sweeps."""

import json
import unittest
from copy import deepcopy

import flip_router_report as report


class RouterReportTests(unittest.TestCase):
    def setUp(self):
        edge = json.loads(report.EDGE.read_text())
        self.layer = edge["layers"][2]["ffn_moe_logits"]
        self.controls = edge["rows"][:2]
        self.routes = json.loads((report.ARCHIVE / "routes.json").read_text())
        self.positions = report.validate_routes(self.routes, self.layer)
        self.rows = [
            json.loads(s)
            for s in (report.ARCHIVE / "rows.jsonl").read_text().splitlines()
        ]

    def test_complete_sweep(self):
        groups = report.validate_rows(self.rows, self.positions, self.controls)
        self.assertEqual([len(g) for g in groups], [22, 22])
        self.assertEqual([g[0]["answer"] for g in groups], ["5", "1"])
        self.assertEqual(groups[0][1]["positions"], [212])
        self.assertEqual(groups[0][1]["answer"], "1")
        self.assertIn("159 ↔ 75", report.summarize(report.ARCHIVE))

    def test_rebuild_hashes(self):
        edge = json.loads(report.EDGE.read_text())["config"]
        config = json.loads((report.ARCHIVE / "config.json").read_text())
        config["hashes"]["llama-server"] = "1" * 64
        report.validate_config(config, edge, True)
        with self.assertRaises(ValueError):
            report.validate_config(config, edge, False)
        config["hashes"]["llama-server"] = "oops"
        with self.assertRaises(ValueError):
            report.validate_config(config, edge, True)

    def test_invalid_routes(self):
        for key, bad in [
            ("pos", 212),
            ("pos", 1381),
            ("base", 256),
            ("donor", self.routes[1]["base"]),
            ("values", [[1, 1], [1, 2]]),
            ("values", [[2, 1], [2, 1]]),
            ("values", [[2, 1], [1, float("inf")]]),
        ]:
            routes = deepcopy(self.routes)
            routes[1][key] = bad
            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                report.validate_routes(routes, self.layer)
        with self.assertRaises(ValueError):
            report.validate_routes(self.routes[:-1], self.layer)

    def test_incomplete_sweep(self):
        for rows in (
            self.rows[:-1],
            self.rows[::-1],
            self.rows[:22] * 2,
            self.rows + [self.rows[0]],
        ):
            with self.assertRaises(ValueError):
                report.validate_rows(rows, self.positions, self.controls)

    def test_invalid_measurement(self):
        for index, field, value in [
            (0, "raw", [1, 2]),
            (1, "positions", [447]),
            (21, "positions", self.positions[:-1]),
            (23, "delta", 0),
            (1, "answer", "5"),
            (1, "sha256", "wrong"),
            (1, "cache_n", 13),
            (1, "created", [865]),
            (1, "restored", [865]),
            (1, "batches", [1381]),
            (1, "finish", "stop"),
            (1, "top", []),
            (1, "raw", [float("nan"), 2]),
            (1, "raw", [7, 6]),
        ]:
            rows = list(self.rows)
            rows[index] = {**rows[index], field: value}
            with self.subTest(index=index, field=field), self.assertRaises(ValueError):
                report.validate_rows(rows, self.positions, self.controls)
