"""Check independent units, cumulative crossover, and trace failures."""

import json
import re
import unittest

from cpu_report import ARCHIVE, paired, sustained, validate
from cpu_sessions import SIZES, cases, prompts


class TestCPUStudy(unittest.TestCase):
    def test_crossover_needs_persistent_lead(self):
        self.assertEqual(sustained([-1, 1, 0, 2, 1]), 4)
        self.assertIsNone(sustained([1, -1, 0]))
        self.assertEqual(sustained([0.1, 1]), 1)

    def test_savings_include_initial_cost(self):
        stock = [{"seconds": v} for v in [2, 4, 5]]
        extra = [{"seconds": v} for v in [4, 2, 1]]
        self.assertEqual(paired(stock, extra), [-2, 0, 4])

    def test_reversal_keeps_inputs_fixed(self):
        self.assertEqual(cases(0), cases(1))
        for size, mode in cases(0):
            first = list(prompts(0, size, mode))
            self.assertEqual(first, list(prompts(1, size, mode)))
            self.assertNotEqual(first, list(prompts(2, size, mode)))

    def test_edits_persist_and_labels_match_source(self):
        for size in SIZES:
            previous = {}
            last = None
            for i, (prompt, expected, edit) in enumerate(prompts(0, size, "mixed")):
                entries = dict(
                    re.findall(r"def item_(\d+)\(\):\n    return (\d+)", prompt)
                )
                self.assertEqual(len(entries), size)
                target = re.search(r"What does item_(\d+)", prompt)[1]
                self.assertEqual(entries[target], expected)
                self.assertEqual(edit, i in (3, 5))
                if i:
                    changed = {k for k in entries if entries[k] != previous[k]}
                    self.assertEqual(changed, {target} if edit else set())
                if edit:
                    self.assertEqual(target, last)
                last, previous = target, entries

    def test_reject_unavailable_restore(self):
        with (ARCHIVE / "sessions.jsonl").open() as stream:
            row = json.loads(next(stream))
        t = row["turns"][1]
        t["timings"]["cache_n"] -= 1
        t["timings"]["prompt_n"] += 1
        t["trace"]["restored"] = [t["timings"]["cache_n"]]
        with self.assertRaisesRegex(ValueError, "Invalid restore"):
            validate(row)

    def test_reversed_targets_and_answers(self):
        from reverse_probe import reverse_inputs

        positions = []
        for prompt, answer, edit in reverse_inputs():
            values = dict(re.findall(r"def item_(\d+)\(\):\n    return (\d+)", prompt))
            target = re.search(r"What does item_(\d+)", prompt)[1]
            self.assertEqual(values[target], answer)
            if edit:
                positions.append(int(target))
        self.assertEqual(positions, [46, 24])

    def test_readme_table_from_raw_times(self):
        from statistics import median

        from cpu_report import ROOT, load

        _, sets, data = load(ARCHIVE)
        readme = (ROOT / "README.md").read_text()
        for size in SIZES:
            cells = [str(size)]
            for mode, turn in [
                ("lookup", None),
                ("mixed", None),
                ("mixed", 3),
                ("mixed", 5),
            ]:
                savings = [
                    sum(
                        sign * item["seconds"]
                        for arm, sign in [("stock-512", 1), ("extra-512", -1)]
                        for block in (2 * file_id, 2 * file_id + 1)
                        for i, item in enumerate(data[block, arm, size, mode])
                        if turn is None or turn == i
                    )
                    / 2
                    for file_id in range(sets)
                ]
                value = median(savings)
                cells.append(f"{abs(value):.2f} s {'saved' if value > 0 else 'slower'}")
            self.assertIn("| " + " | ".join(cells) + " |", readme)
