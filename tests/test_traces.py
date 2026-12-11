"""Reject plausible measurement mistakes before reporting cache savings."""

import json
import unittest

from report import ARCHIVE, replay, validate
from workloads import tasks


class TestTraces(unittest.TestCase):
    def setUp(self):
        rows = (ARCHIVE / "trials.jsonl").read_text().splitlines()
        self.row = next(
            r
            for r in map(json.loads, rows)
            if r["kind"] == "edit" and r["follow"]["trace"]["restored"]
        )
        self.case = next(item for item in tasks(self.row["block"]) if item["id"] == self.row["id"])

    def test_mismatched_prompt(self):
        with self.assertRaisesRegex(ValueError, "Prompt drift"):
            validate(self.row, dict(self.case, follow=self.case["prime"]))

    def test_invalid_reuse_after_edit(self):
        self.row["follow"]["trace"]["shared"] = self.row["follow"]["timings"]["cache_n"] - 1
        with self.assertRaisesRegex(ValueError, "Impossible reuse"):
            validate(self.row, self.case)

    def test_wrong_checkpoint_in_log(self):
        self.row["follow"]["trace"]["restored"][0] += 1
        with self.assertRaisesRegex(ValueError, "Restoration disagrees"):
            validate(self.row, self.case)

    def test_excludes_new_text_from_replay(self):
        request = {"follow": {"timings": {"cache_n": 80, "prompt_n": 20}, "trace": {"shared": 95}}}
        self.assertEqual(replay(request), 15)

    def test_missing_reference(self):
        self.row["control"] = None
        with self.assertRaisesRegex(ValueError, "Uncached control"):
            validate(self.row, self.case)

    def test_invalid_baseline(self):
        self.row["control"]["timings"]["prompt_n"] += 1
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            validate(self.row, self.case)
