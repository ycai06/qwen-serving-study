"""Check the published quality summary directly against the retained raw responses."""

import json
import unittest
from collections import defaultdict

from checkpoint_bench import ROOT
from transfer import tasks


class TransferClaims(unittest.TestCase):
    def test_response_counts_and_uncached_replay(self):
        readme = (ROOT / "README.md").read_text()
        records = (ROOT / "results/transfer/trials.jsonl").read_text().splitlines()
        expected = {}
        prompts = set()
        controls = defaultdict(set)
        replay = defaultdict(list)
        cached = uncached = changed = both_wrong = total = 0
        for record in records:
            row = json.loads(record)
            block, policy, kind = row["block"], row["policy"], row["kind"]
            if block not in expected:
                expected[block] = {task["kind"]: task for task in tasks(block)}
            task = expected[block][kind]
            if kind == "37":
                prime = row["prime"]
                self.assertEqual(prime["timings"]["cache_n"], 0)
                self.assertEqual(prime["timings"]["prompt_n"], 1381)
                self.assertEqual(prime["trace"]["restored"], [])
                replay[policy].append(prime["answer"].strip())
                continue
            prompts.add(task["follow"])
            a = row["follow"]["answer"].strip()
            b = row["control"]["answer"].strip()
            controls[task["follow"]].add(b)
            total += 1
            cached += a == task["expected"]
            uncached += b == task["expected"]
            changed += a != b
            both_wrong += a != b and task["expected"] not in (a, b)
        self.assertEqual(len(replay), 4)
        for policy, replies in replay.items():
            self.assertEqual(replies, ["59" if policy == "stock" else "100"] * 28)
        self.assertEqual(total, len(prompts) * 4)
        varied = sum(len(answers) > 1 for answers in controls.values())
        for claim in (
            f"{cached} of {total} cached answers",
            f"{uncached} of {total} uncached answers",
            f"Of {changed} disagreements, {both_wrong} left both answers wrong",
            f"{varied} of {len(prompts)} questions",
        ):
            self.assertIn(claim, readme)
