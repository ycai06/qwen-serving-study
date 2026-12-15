import json
import re
import unittest
from collections import Counter
from itertools import pairwise, permutations

from placement import KINDS, POLICIES, cases, order
from placement_report import ARCHIVE, validate_request
from transfer import tasks
from transfer_report import scores


class PlacementTests(unittest.TestCase):
    def test_order_balances_positions_and_predecessors(self):
        schedules = [order(b) for b in range(4)]
        for column in zip(*schedules, strict=True):
            self.assertCountEqual(column, POLICIES)
        edges = Counter(edge for schedule in schedules for edge in pairwise(schedule))
        self.assertEqual(edges, Counter(permutations(POLICIES, 2)))

    def test_positions_and_labels(self):
        items = cases(0)
        self.assertCountEqual([case["kind"] for case in items], KINDS)
        for case in items:
            a, b = case["prime"].splitlines(), case["follow"].splitlines()
            changes = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
            kind = case["kind"]
            if kind.isdigit():
                self.assertEqual(changes, [2 * (96 - int(kind)) + 2])
            else:
                self.assertEqual(changes, [] if kind == "repeat" else [len(a) - 1])
            for lines, field in [(a, "prime_expected"), (b, "expected")]:
                idx = int(re.search(r"item_(\d+)", lines[-1])[1])
                self.assertEqual(lines[2 * idx + 2].split()[-1], case[field])

    def test_transfer_labels_change_and_replay_is_exact(self):
        original = next(c for c in cases(27) if c["kind"] == "37")
        self.assertEqual(original["prime_expected"], "100")
        for b in range(8):
            self.assertIn(original, tasks(b))
            for case in tasks(b):
                self.assertNotEqual(case["expected"], case["prime_expected"])

    def test_different_wrong_answers_are_not_improvements(self):
        case = {"prime_expected": "7", "expected": "8"}
        group = [
            ({"follow": {"answer": x}, "control": {"answer": y}}, case)
            for x, y in [("7", "2"), ("8", "1"), ("2", "8"), ("8", "8")]
        ]
        self.assertEqual(scores(group), (2, 2, 3, 1, 1, 1))

    def test_impossible_restore(self):
        with (ARCHIVE / "trials.jsonl").open() as stream:
            row = json.loads(next(stream))
        row["follow"]["trace"]["restored"] = [-1]
        with self.assertRaisesRegex(ValueError, "Unknown restore"):
            validate_request(row["follow"], row["prime"])
