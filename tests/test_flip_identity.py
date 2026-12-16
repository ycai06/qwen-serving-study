"""Verify identity counterfactuals and a complete synthetic schedule offline."""

import ast
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import flip_identity as identity


def definitions(prompt):
    lines = prompt.splitlines()
    functions = ast.parse("\n".join(lines[1:-1])).body
    return [(f.name, f.body[0].value.value) for f in functions]


def synthetic():
    for offset in identity.OFFSETS:
        batches = (
            [13, 852, 516 - offset, offset - 4, 4] if offset else [13, 852, 512, 4]
        )
        for item in identity.schedule(offset):
            yield {
                "id": item["id"],
                "offset": offset,
                "sha256": hashlib.sha256(item["prompt"].encode()).hexdigest(),
                "prompt_n": 1381,
                "cache_n": 0,
                "created": [],
                "restored": [],
                "top": [],
                "finish": "stop",
                "answer": "100",
                "seconds": 1.0,
                "batches": [*batches, 1, 1, 1],
                "raw": [24.0, 23.0],
            }


class IdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(synthetic())

    def render(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = json.loads(
                (identity.ROOT / "results/flip/controls/config.json").read_text()
            )
            config["experiment"] = "identity"
            (directory / "config.json").write_text(json.dumps(config))
            (directory / "rows.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows)
            )
            return identity.summarize(directory)

    def test_observed_failure_schedules(self):
        with (identity.ROOT / "results/flip/controls/rows.jsonl").open() as stream:
            selected = [
                r
                for r in map(json.loads, stream)
                if r["policy"] == "stock"
                and not r["scores"]
                and r["answer"].strip() == "59"
                and (
                    r["condition"] == "no-write" or r["condition"].startswith("split-")
                )
            ]
        offsets = [
            0 if r["condition"] == "no-write" else int(r["condition"].split("-")[1])
            for r in selected
        ]
        self.assertEqual(tuple(offsets), identity.OFFSETS)
        self.assertEqual(len(self.rows), 1197)
        ids = {item["id"] for item in identity.variants()}
        orders = set()
        for offset in identity.OFFSETS:
            order = tuple(item["id"] for item in identity.schedule(offset))
            self.assertEqual(len(order), 171)
            self.assertEqual(set(order), ids)
            self.assertEqual(
                order, tuple(item["id"] for item in identity.schedule(offset))
            )
            orders.add(order)
        self.assertEqual(len(orders), 7)

    def test_labels_and_only_intended_swaps(self):
        cases = list(identity.variants())
        self.assertEqual(len({item["prompt"] for item in cases}), 171)
        self.assertEqual(
            Counter(c["group"] for c in cases),
            {"original": 1, "name": 85, "position": 85},
        )
        original = cases[0]["prompt"]
        before = definitions(original)
        self.assertEqual(before[59], ("item_59", 100))
        self.assertEqual([k for k, _ in before], [f"item_{i}" for i in range(96)])
        for case in cases:
            with self.subTest(key=case["id"]):
                prompt = case["prompt"]
                after = definitions(prompt)
                query = f"item_{case['target']}"
                self.assertEqual(prompt.splitlines()[0], original.splitlines()[0])
                self.assertEqual(
                    prompt.splitlines()[-1], f"What does {query}() return?"
                )
                self.assertEqual(after[case["position"]], (query, 100))
                self.assertEqual(case["expected"], "100")
                expected = before.copy()
                if case["group"] != "original":
                    kind, i = case["id"].split("-")
                    i = int(i)
                    self.assertEqual(kind, case["group"])
                    self.assertIn(i, set(range(10, 96)) - {59})
                    expected[i], expected[59] = expected[59], expected[i]
                    if kind == "name":
                        expected = [
                            (name, before[j][1]) for j, (name, _) in enumerate(expected)
                        ]
                self.assertEqual(after, expected)

    def test_classify_suffix_index_and_other(self):
        outputs = {
            "original": "59",
            "name-41": "41",
            "name-42": "59",
            "name-43": "88",
            "position-41": "59",
            "position-42": "42",
        }
        rows = []
        for r in self.rows:
            if r["id"] in outputs:
                value = outputs[r["id"]]
                r = {
                    **r,
                    "answer": value,
                    "raw": [20.0, 24.0],
                    "batches": r["batches"][:-1],
                }
            rows.append(r)
        report = self.render(rows)
        self.assertIn("| original | 0 | 0 | 0 | 7 | 0 |", report)
        self.assertIn("| name | 574 | 7 | 7 | 0 | 7 |", report)
        self.assertIn("| position | 581 | 7 | 7 | 0 | 0 |", report)
        self.assertIn("| stock | 41 | 59 | `41` | suffix |", report)
        self.assertIn("| 112 | 59 | 42 | `42` | index |", report)

    def test_missing_extra_or_reordered(self):
        for rows in [
            self.rows[:-1],
            self.rows + self.rows[:1],
            [self.rows[1], self.rows[0], *self.rows[2:]],
        ]:
            with self.subTest(count=len(rows)), self.assertRaises(ValueError):
                self.render(rows)

    def test_reject_record_drift(self):
        for key, value in [
            ("sha256", "0" * 64),
            ("offset", 6),
            ("cache_n", 1),
            ("prompt_n", 1380),
            ("created", [13]),
            ("restored", [865]),
            ("finish", "length"),
            ("raw", [float("nan"), 0]),
            ("top", [1]),
            ("batches", [13, 852, 448, 64, 4]),
            ("batches", [13, 852, 512, 4, 2]),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.render([{**self.rows[0], key: value}, *self.rows[1:]])
