"""Check the diagnostic interventions and the independent sampling frame."""

import hashlib
import json
import re
import unittest
from itertools import product

from flip_inputs import examples, heldout
from placement import cases


class FlipInputsTests(unittest.TestCase):
    def inspect_prompt(self, record):
        """Recover labels from the text without executing any generated source."""
        self.assertEqual(set(record), {"id", "prompt", "expected", "target"})
        self.assertTrue(all(isinstance(x, str) for x in record.values()))
        text = record["prompt"].splitlines()
        self.assertEqual(len(text), 194)
        self.assertEqual(
            text[0],
            "Read the Python source. Return only the integer from the requested function.",
        )
        self.assertRegex(record["target"], r"^[1-9][0-9]$")
        self.assertEqual(text[-1], f"What does item_{record['target']}() return?")
        definitions = []
        for name, body in zip(text[1:-1:2], text[2:-1:2], strict=True):
            header = re.fullmatch(r"def item_(\d+)\(\):", name)
            literal = re.fullmatch(r"    return ([1-9]\d{2})", body)
            self.assertIsNotNone(header)
            self.assertIsNotNone(literal)
            definitions.append((int(header[1]), int(literal[1])))
        self.assertCountEqual([name for name, _ in definitions], range(96))
        self.assertEqual(len({value for _, value in definitions}), 96)
        self.assertEqual(
            str(dict(definitions)[int(record["target"])]), record["expected"]
        )
        return definitions

    def test_exact_replay_and_value_only_controls(self):
        case = next(c for c in cases(27) if c["kind"] == "37")
        records = examples()
        self.assertEqual(records[0]["id"], "original")
        self.assertEqual(records[0]["prompt"], case["prime"])
        self.assertEqual(records[0]["expected"], "100")
        by_id = {r["id"]: r["prompt"] for r in records}
        self.assertEqual(by_id["value-955"], case["follow"])
        self.assertEqual(
            by_id["value-101"], case["prime"].replace("return 100", "return 101")
        )

    def test_full_factorial_and_only_intended_changes(self):
        records = examples()
        self.assertEqual(len(records), 24)
        self.assertEqual(len({r["prompt"] for r in records}), 24)
        self.assertEqual(len({r["id"] for r in records}), 24)
        for prefix in ("", "replica-"):
            group = [
                r for r in records if r["id"].startswith("replica-") == bool(prefix)
            ]
            base = self.inspect_prompt(
                next(r for r in group if r["id"] == prefix + "original")
            )
            observed = []
            for record in group:
                definitions = self.inspect_prompt(record)
                target = int(record["target"])
                value = int(record["expected"])
                position = definitions.index((target, value))
                observed.append((target, position, value))
                # Undo each independent intervention and recover the entire source.
                definitions[59], definitions[position] = (
                    definitions[position],
                    definitions[59],
                )
                names, values = map(list, zip(*definitions, strict=True))
                names[59], names[target] = names[target], names[59]
                values[59] = 100
                self.assertEqual(list(zip(names, values, strict=True)), base)
            self.assertCountEqual(
                observed, product((59, 41), (59, 27), (100, 101, 955))
            )

    def test_holdout_has_independent_files_and_balanced_strata(self):
        records = list(heldout())
        self.assertEqual(len(records), 256)
        self.assertEqual(len({r["id"] for r in records}), 256)
        sources = {r["prompt"].rsplit("\n", 1)[0] for r in records}
        self.assertEqual(len(sources), 256)
        self.assertTrue(
            sources.isdisjoint(r["prompt"].rsplit("\n", 1)[0] for r in examples())
        )
        for record in records:
            definitions = self.inspect_prompt(record)
            self.assertEqual([x for x, _ in definitions], list(range(96)))
            self.assertTrue(10 <= int(record["target"]) <= 95)
            self.assertEqual(
                100 in dict(definitions).values(), record["expected"] == "100"
            )
        for start in range(0, 256, 8):
            forced = [r["expected"] == "100" for r in records[start : start + 8]]
            self.assertEqual(sum(forced[:4]), 2)
            self.assertEqual(forced[4:], [not flag for flag in forced[:4]])

    def test_frozen_holdout_schedule(self):
        payload = json.dumps(list(heldout()), sort_keys=True).encode()
        self.assertEqual(
            hashlib.sha256(payload).hexdigest(),
            "9191023f266cfd00678245726b810949e19cc540555eebf70d2b0eb837de5385",
        )
