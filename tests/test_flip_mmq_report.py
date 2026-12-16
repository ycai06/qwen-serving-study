"""Regression checks on the archived MMQ probe. No GPU or local dumps required."""

import json
import struct
import unittest

import flip_mmq_report as mmq


class MMQReportTest(unittest.TestCase):
    def setUp(self):
        self.summary = json.loads(mmq.SUMMARY.read_text())
        self.comparisons = self.summary["comparisons"]
        self.baseline = self.comparisons["stock-baseline/extra-baseline"]

    def test_archived_capture_controls_and_report(self):
        indexed = mmq.validate(self.summary)
        self.assertEqual(len(indexed), 32)
        self.assertEqual(len(self.comparisons), 22)
        for (policy, name, on), row in indexed.items():
            if on:
                plain = indexed[policy, name, False]
                self.assertEqual(row["raw"], plain["raw"])
                self.assertEqual(row["answer"], plain["answer"])
        self.assertEqual(mmq.report(self.summary), mmq.REPORT.read_text())

    def test_baseline_tile_alignment_and_tail(self):
        output = self.baseline[mmq.DEST]
        self.assertEqual([region["rows"] for region in output], [0, 96, 64])
        self.assertEqual(
            [region["rows"] for region in self.baseline[mmq.SOURCE][:2]], [0, 0]
        )
        windows = [[977, 993], [1089, 1121], [1201, 1249]]
        self.assertEqual(output[1]["windows"], windows)
        self.assertEqual(mmq.crossover(128, 112), windows)
        self.assertEqual(output[1]["words"], 159688)

    def test_alignment_does_not_guarantee_same_answer(self):
        rows = mmq.validate(self.summary)
        aligned = self.comparisons["stock-width128/extra-width128"][mmq.DEST]
        self.assertEqual([region["rows"] for region in aligned], [0, 0, 64])
        self.assertEqual(rows["stock", "width128", True]["answer"], "59")
        self.assertEqual(rows["extra", "width128", True]["answer"], "100")

    def test_reduction_grid_also_affects_earlier_launch(self):
        rows = mmq.validate(self.summary)
        stock = rows["stock", "one-tile", True]
        self.assertEqual(stock["answer"], "100")
        for i in (0, 2):
            self.assertEqual(stock["shapes"][i], [512, 128, 128, 64, 84, 64])
        diff = self.comparisons["stock-baseline/stock-one-tile"]
        self.assertEqual(diff[mmq.DEST][0]["windows"], [[13, 525]])
        self.assertEqual(diff[mmq.DEST][1]["rows"], 448)
        self.assertFalse(any(region["rows"] for region in diff[mmq.SOURCE]))

    def test_reject_bad_controls(self):
        for key, value in [
            ("capture", True),
            ("cache_n", 1),
            ("created", [865]),
            ("sha256", "0" * 64),
            ("batches", [13, 852, 448, 64, 4]),
            ("raw", [0, float("nan")]),
            ("hashes", {mmq.DEST: "0" * 64}),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                row = self.summary["rows"][0]
                mmq.validate(
                    dict(
                        self.summary,
                        rows=[{**row, key: value}, *self.summary["rows"][1:]],
                    )
                )

    def test_reject_grid_override_on_baseline(self):
        self.summary["rows"][0]["shapes"][2][-1] = 64
        with self.assertRaisesRegex(ValueError, "reduction grid"):
            mmq.validate(self.summary)

    def test_reject_missing_comparison(self):
        self.comparisons.pop("stock-baseline/stock-dense")
        with self.assertRaisesRegex(ValueError, "comparison schedule"):
            mmq.validate(self.summary)

    def test_reject_digest_inconsistent_with_windows(self):
        hashes = self.summary["region_hashes"]
        hashes["stock-baseline"][mmq.DEST][1] = hashes["extra-baseline"][mmq.DEST][1]
        with self.assertRaisesRegex(ValueError, "digest"):
            mmq.validate(self.summary)

    def test_reject_bad_counts_and_ranges(self):
        regions = self.baseline[mmq.DEST]
        original = regions[1]
        for change in [
            {"rows": 95},
            {"words": 96 * 2048 + 1},
            {"words": 95},
            {"windows": [[864, 960]]},
            {"windows": [[1200, 1264], [1250, 1282]]},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                regions[1] = {**original, **change}
                mmq.validate(self.summary)

    def test_bitwise_differences_respect_bounds(self):
        zeros = bytes(24)
        signed = struct.pack("<6f", -0.0, -0.0, -0.0, 0.0, -0.0, -0.0)
        self.assertEqual(
            mmq.differences(zeros, signed, 1, 1, 5),
            {"rows": 3, "words": 3, "windows": [[1, 3], [4, 5]]},
        )
