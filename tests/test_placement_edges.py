"""Boundary cases for checkpoint selection in the 1,381-token position sweep."""

import unittest

from placement_report import validate_positions

LENGTH = 1381
POSITIONS = {
    "stock": (13, 865, 1377),
    "extra": (13, 865, 1313, 1377),
    "shift68": (13, 865, 1313),
    "shift32": (13, 865, 1349),
}


def trial(policy, shared, cached):
    return {
        "policy": policy,
        "prime": {
            "trace": {"created": [[n, 63.094] for n in POSITIONS[policy]]},
            "timings": {"cache_n": 0, "prompt_n": LENGTH},
        },
        "follow": {
            "trace": {"shared": shared, "restored": [cached]},
            "timings": {"cache_n": cached, "prompt_n": LENGTH - cached},
        },
    }


class PlacementEdgeTests(unittest.TestCase):
    def test_nearest_checkpoint_at_and_before_boundary(self):
        for policy, positions in POSITIONS.items():
            for position in positions[1:]:
                with self.subTest(policy=policy, position=position):
                    before = max(n for n in positions if n < position)
                    validate_positions(
                        trial(policy, position, position), LENGTH, LENGTH
                    )
                    validate_positions(
                        trial(policy, position - 1, before), LENGTH, LENGTH
                    )

    def test_repeated_prompt_uses_last_snapshot(self):
        for policy, positions in POSITIONS.items():
            with self.subTest(policy=policy):
                validate_positions(trial(policy, LENGTH, positions[-1]), LENGTH, LENGTH)

    def test_reject_earlier_but_saved_restore(self):
        with self.assertRaises(ValueError):
            validate_positions(trial("shift32", 1349, 865), LENGTH, LENGTH)

    def test_reject_restore_beyond_shared_prefix(self):
        with self.assertRaises(ValueError):
            validate_positions(trial("shift32", 1348, 1349), LENGTH, LENGTH)

    def test_reject_missing_restore(self):
        row = trial("shift32", 1349, 1349)
        row["follow"]["trace"]["restored"] = []
        with self.assertRaises(ValueError):
            validate_positions(row, LENGTH, LENGTH)

    def test_reject_inconsistent_cache_counter(self):
        row = trial("shift32", 1349, 865)
        row["follow"]["trace"]["restored"] = [1349]
        with self.assertRaises(ValueError):
            validate_positions(row, LENGTH, LENGTH)

    def test_reject_wrong_prime_even_if_restore_is_valid(self):
        row = trial("shift32", 1347, 865)
        row["prime"]["trace"]["created"][-1][0] = 1348
        with self.assertRaises(ValueError):
            validate_positions(row, LENGTH, LENGTH)
