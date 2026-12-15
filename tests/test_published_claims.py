"""Cross-check README claims directly against archived wall times and responses."""

import json
import re
import unittest
from collections import Counter, defaultdict
from statistics import mean, median

from placement import ROOT, cases


def records(name):
    with (ROOT / "results" / name).open() as stream:
        yield from map(json.loads, stream)


def duration(delta):
    return f"{abs(delta) * 1000:.0f} ms {'faster' if delta > 0 else 'slower'}"


class PublishedClaims(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.readme = (ROOT / "README.md").read_text().replace("**", "").replace("`", "")
        cls.sweep = defaultdict(dict)
        for row in records("placement/trials.jsonl"):
            cls.sweep[row["kind"], row["policy"]][row["block"]] = row

    def test_hybrid_wins_after_averaging_orders(self):
        totals = defaultdict(dict)
        requests = 0
        for row in records("hybrid/sessions.jsonl"):
            turns = row["turns"]
            requests += len(turns)
            self.assertTrue(all(t["answer"].strip() == t["expected"] for t in turns))
            key = row["mode"], row["size"], turns[0]["sha256"]
            totals[key][row["block"] % 2, row["arm"]] = sum(t["seconds"] for t in turns)
        self.assertIn(f"All {requests:,} hybrid replay requests", self.readme)
        by_mode = defaultdict(list)
        longest = []
        for (mode, size, _), times in totals.items():
            savings = [times[i, "stock-512"] - times[i, "extra-512"] for i in (0, 1)]
            by_mode[mode].append(mean(savings))
            if size == 96 and mode == "mixed":
                longest.append(savings)
        for mode, phrase in [
            ("lookup", "unchanged files"),
            ("mixed", "files with edits"),
        ]:
            values = by_mode[mode]
            self.assertIn(
                f"{sum(x > 0 for x in values)} of {len(values)} {phrase}", self.readme
            )
        flips = sum(a * b < 0 for a, b in longest)
        self.assertIn(f"{flips} of {len(longest)} files changed winners", self.readme)
        self.assertIn(f"{median(map(mean, longest)):.2f} seconds", self.readme)

    def test_paired_savings_and_prime_payloads(self):
        stock = self.sweep["question", "stock"]
        for policy in ("stock", "extra", "shift68", "shift32"):
            rows = self.sweep["question", policy]
            self.assertEqual(rows.keys(), stock.keys())
            prime = rows[0]["prime"]
            offsets = [
                prime["timings"]["prompt_n"] - p
                for p, _ in prime["trace"]["created"]
                if p != 13
            ]
            label = ", ".join(map(str, offsets)) + (
                " (stock)" if policy == "stock" else ""
            )
            mib = median(
                sum(m for _, m in r["prime"]["trace"]["created"]) for r in rows.values()
            )
            follow, total = [], []
            for b, row in rows.items():
                saving = stock[b]["follow"]["seconds"] - row["follow"]["seconds"]
                follow.append(saving)
                total.append(
                    saving + stock[b]["prime"]["seconds"] - row["prime"]["seconds"]
                )
            cells = (
                ["Reference", "Reference"]
                if policy == "stock"
                else [duration(median(follow)), duration(median(total))]
            )
            self.assertIn(
                f"| {label} | {mib:.1f} MiB | " + " | ".join(cells) + " |", self.readme
            )
            if policy == "shift32":
                self.assertIn(
                    f"{1000 * median(follow):.0f} ms on the follow-up", self.readme
                )
                self.assertIn(
                    f"{-1000 * median(total):.0f} ms longer and won", self.readme
                )
                before, after = [
                    {r["follow"]["timings"]["prompt_n"] for r in group.values()}
                    for group in (stock, rows)
                ]
                self.assertEqual((before, after), ({516}, {32}))
                self.assertIn("516 to 32 tokens", self.readme)
                self.assertIn(
                    f"won {sum(d > 0 for d in total)} of {len(total)} comparisons",
                    self.readme,
                )
        repeat = self.sweep["repeat", "stock"]
        cost = median(
            self.sweep["repeat", "shift32"][b]["follow"]["seconds"]
            - r["follow"]["seconds"]
            for b, r in repeat.items()
        )
        self.assertIn(
            f"{1000 * cost:.0f} ms longer on the repeated follow-up", self.readme
        )

    def test_summary_matches_verified_bootstrap_table(self):
        # The standalone uncertainty check regenerates the bootstrap estimates.
        report = (ROOT / "docs/placement-uncertainty.md").read_text()
        match = re.search(
            r"\| New question \| shift32 \| -?\d+ \| -(\d+) to \+(\d+) \|", report
        )
        self.assertIsNotNone(match)
        self.assertIn(f"{match[1]} ms slower to {match[2]} ms faster", self.readme)

    def test_penultimate_edit_at_the_boundary(self):
        rows = self.sweep["2", "shift32"]
        counts = Counter(r["follow"]["timings"]["prompt_n"] for r in rows.values())
        self.assertEqual(counts, {516: len(rows) - 1, 32: 1})
        self.assertIn(f"516 tokens in {counts[516]} files", self.readme)
        trace = rows[15]["follow"]["trace"]
        self.assertEqual(trace["shared"] - rows[0]["follow"]["trace"]["shared"], 2)
        self.assertEqual(trace["restored"], [trace["shared"]])
        self.assertEqual(rows[15]["follow"]["timings"]["prompt_n"], 32)
        case = next(c for c in cases(15) if c["kind"] == "2")
        self.assertIn(
            f"file 15, changing {case['prime_expected']} to {case['expected']}",
            self.readme,
        )
        self.assertIn(f"checkpoint at token {trace['shared']:,}", self.readme)

    def test_wrong_neighbor_answer(self):
        case = next(c for c in cases(44) if c["kind"] == "2")
        neighbor = (
            case["follow"].split("def item_95():\n    return ")[1].splitlines()[0]
        )
        self.assertNotIn(neighbor, (case["expected"], case["prime_expected"]))
        for policy in ("stock", "shift32", "extra", "shift68"):
            reply = self.sweep["2", policy][44]["follow"]["answer"].strip()
            self.assertEqual(
                reply, neighbor if policy in ("stock", "shift32") else case["expected"]
            )
        self.assertEqual(
            self.sweep["2", "stock"][44]["control"]["answer"].strip(), neighbor
        )
        self.assertIn(
            f"file 44, the expected answer after an edit was {case['expected']}",
            self.readme,
        )
        self.assertIn(f"32-token policy returned {neighbor}", self.readme)
        self.assertIn(f"other two policies returned {case['expected']}", self.readme)
        self.assertIn(f"old target value was {case['prime_expected']}", self.readme)
