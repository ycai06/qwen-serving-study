"""Synthetic offline records for the matched fresh-file report."""

import copy
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import flip_validation_report as report


def synthetic(task):
    block, policy, case = task
    return {
        "block": block,
        "policy": policy,
        "id": case["id"],
        "sha256": report.fingerprint(case["prompt"]),
        "answer": case["expected"],
        "prompt_n": 1381,
        "cache_n": 0,
        "restored": [],
        "created": [13, 865, 1313, 1377] if policy == "extra" else [13, 865, 1377],
        "finish": "stop",
        "top": [],
        "raw": [],
        "batches": [],
        "kv_mib": {"stock": 80, "extra": 80, "v16": 116.5, "kv16": 153}[policy],
        "seconds": 2.0,
    }


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = list(report.schedule())
        cls.rows = [synthetic(task) for task in cls.tasks]

    def test_complete_grid(self):
        files, fresh, repeats, memory = report.validate(self.rows)
        self.assertEqual((len(files), len(fresh), len(repeats)), (256, 1024, 128))
        self.assertEqual(memory["v16"], 116.5)
        self.assertEqual(sum(c["expected"] == "100" for c in files.values()), 128)
        self.assertFalse(any(k == "original" for k, _ in fresh))

    def test_wrong_schedule(self):
        for rows in (
            self.rows[:-1],
            self.rows + self.rows[:1],
            [self.rows[1], self.rows[0], *self.rows[2:]],
        ):
            with self.assertRaises(ValueError):
                report.validate(rows)

    def test_labels_come_from_source(self):
        case = self.tasks[0][2]
        report.validate_label(case)
        with self.assertRaisesRegex(ValueError, "Wrong expected"):
            report.validate_label({**case, "expected": "99"})
        with self.assertRaisesRegex(ValueError, "Wrong target"):
            report.validate_label({**case, "target": "999"})

    def test_reject_invalid_plain_request(self):
        for key, value in [
            ("block", 99),
            ("policy", "other"),
            ("sha256", "incorrect"),
            ("scores", True),
            ("cache_n", 13),
            ("restored", [13]),
            ("prompt_n", 1377),
            ("created", [13, 865]),
            ("batches", [13]),
            ("top", [{}]),
            ("raw", [0.1, 1.2]),
            ("kv_mib", float("inf")),
            ("seconds", float("nan")),
            ("kv_mib", 0),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                report.validate_row({**self.rows[0], key: value}, *self.tasks[0])

    def test_reject_changed_allocation(self):
        rows = self.rows.copy()
        rows[1] = {**rows[1], "kv_mib": 1.25}
        with self.assertRaisesRegex(ValueError, "Inconsistent main KV"):
            report.validate(rows)

    def test_accuracy_and_delta_are_paired(self):
        files = {i: {"expected": "100"} for i in range(3)}
        data = {}
        for i, (x, y) in enumerate([(1, 1), (100, 2), (101, 100)]):
            data[i, "stock"] = {"seconds": x, "answer": "59" if i == 0 else "100"}
            data[i, "v16"] = {"seconds": y, "answer": "59" if i == 1 else " 100\n"}
        # Median paired saving is 1 second. Difference of medians would be 98.
        self.assertEqual(
            report.paired(files, data, "v16", list(files)), (2, 1, 1, 2000, 1000)
        )

    def test_failures_strata_and_replay_separation(self):
        rows = copy.deepcopy(self.rows)
        files = list(report.heldout())
        fixed = next(c for c in files if c["expected"] == "100")
        random = next(c for c in files if c["expected"] != "100")
        for row in rows:
            if row["id"] == "original" and row["policy"] == "stock":
                row.update(answer="59", seconds=1000)
            if row["id"] == fixed["id"] and row["policy"] == "stock":
                row["answer"] = "59"
            if row["id"] == random["id"] and row["policy"] == "v16":
                row["answer"] = "9|9"
        with patch.object(report, "load", return_value=report.validate(rows)):
            text = report.summarize(Path("synthetic"))
        self.assertIn("| 100 | v16 | 128/128 | 1 | 0 |", text)
        self.assertIn("| 101–999 | v16 | 127/128 | 0 | 1 |", text)
        self.assertIn("| All | v16 | 255/256 | 1 | 1 | 2000.0 | +0.0 |", text)
        self.assertIn("| stock | 0/32 | 32 | 0 |", text)
        self.assertIn("| v16 | q8_0 | f16 | 116.50 | +36.50 |", text)
        self.assertIn("9&#124;9", text)
        self.assertEqual(text.count("| heldout-"), 2)

    def test_config(self):
        config = {
            "experiment": "validation",
            "flags": report.FLAGS,
            "weights": json.loads(
                (report.ROOT / "results/checkpoints/weights.json").read_text()
            ),
            "hashes": {
                name: "a" * 64
                for name in (
                    "libllama-server-impl.so",
                    "llama-server",
                    "libllama.so",
                    "libggml-cpu.so",
                    "libggml-cuda.so",
                )
            },
        }
        report.validate_config(config)
        with self.assertRaises(ValueError):
            report.validate_config({**config, "flags": []})
        with self.assertRaises(ValueError):
            report.validate_config({**config, "hashes": {}})
