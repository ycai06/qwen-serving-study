"""Exercise the transfer report with synthetic, temporary data only."""

import json
import tempfile
import unittest
from pathlib import Path

from checkpoint_bench import FLAGS, ROOT
from cpu_sessions import digest
from placement import fingerprint, order
from transfer import tasks
from transfer_report import summarize


def response(answer, cached=False):
    prefix = 13 if cached else 0
    return {
        "answer": answer,
        "seconds": 1.0,
        "timings": {"cache_n": prefix, "prompt_n": 100 - prefix, "predicted_n": 2},
        "trace": {
            "shared": prefix,
            "restored": [prefix] if cached else [],
            "created": [] if cached else [[13, 63.094]],
        },
    }


class TransferValidationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        config = {
            "flags": FLAGS,
            "ubatch": 512,
            "weights": json.loads(
                (ROOT / "results/checkpoints/weights.json").read_text()
            ),
            "patch_sha256": digest(ROOT / "patches/placement.patch"),
        }
        (self.path / "config.json").write_text(json.dumps(config))
        self.rows = []
        for block in range(4):
            items = tasks(block)
            for policy in order(block):
                for case in items:
                    self.rows.append(
                        {
                            "block": block,
                            "policy": policy,
                            "kind": case["kind"],
                            "sha256": fingerprint(case),
                            "prime": response(case["prime_expected"]),
                            "follow": response(case["expected"], cached=True),
                            "control": response(case["expected"]),
                        }
                    )

    def report(self, rows):
        (self.path / "trials.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
        return summarize(self.path)

    def test_complete_cycle(self):
        self.assertEqual(len(self.rows), 64)
        text = self.report(self.rows)
        self.assertIn("| heapq | shift32 | 4/4 | 4/4 | 0 | 0 | 0 | 0 |", text)
        self.assertIn("| stock | 4/4 | 0 | 4/4 |", text)

    def test_detect_input_drift(self):
        self.rows[0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Input drift"):
            self.report(self.rows)

    def test_reject_stock_only_controls(self):
        for row in self.rows:
            if row["policy"] != "stock":
                del row["control"]
        with self.assertRaisesRegex(ValueError, "Wrong control schedule"):
            self.report(self.rows)

    def test_reject_cached_control(self):
        self.rows[0]["control"] = self.rows[0]["follow"]
        with self.assertRaisesRegex(ValueError, "Unexpected state reuse"):
            self.report(self.rows)

    def test_incomplete_cycle(self):
        for length in (0, 1, 4, 16, 48, 63):
            with (
                self.subTest(length=length),
                self.assertRaisesRegex(ValueError, "Incomplete policy order cycle"),
            ):
                self.report(self.rows[:length])
