"""Counterfactuals for the item_59 failure and an independent, stratified holdout.

The 24 diagnostic prompts reuse two source backgrounds. Treat one background as
one experimental unit, even if every variant is run repeatedly. The holdout
uses 256 fresh files with ordinary, index-ordered identifiers. It estimates
performance separately for a forced 100 and for other three-digit targets.
Neither stratum alone estimates performance on a natural workload.

All records contain four strings. The target is the numeric identifier suffix,
which can differ from the function's zero-based position in the diagnostics.
"""

import random
import re
from collections.abc import Iterator
from itertools import product

from placement import cases, render

_SIZE = 96
_ORIGINAL = 59
_RENAMED = 41
_MOVED = 27
_LITERALS = (100, 101, 955)
_HOLDOUT_SEED = 30_941_700


def _variant(
    values: list[int], rename: bool, move: bool, literal: int
) -> dict[str, str]:
    """Swap two names and two definition positions independently."""
    entries = values.copy()
    entries[_ORIGINAL] = literal
    names = list(range(_SIZE))
    if rename:
        names[_ORIGINAL], names[_RENAMED] = names[_RENAMED], names[_ORIGINAL]
    target = names[_ORIGINAL]
    definitions = list(zip(names, entries, strict=True))
    if move:
        definitions[_ORIGINAL], definitions[_MOVED] = (
            definitions[_MOVED],
            definitions[_ORIGINAL],
        )
    # Reuse the sweep's exact instruction and question, including whitespace.
    lines = render(entries, target).splitlines()
    body = [f"def item_{name}():\n    return {value}" for name, value in definitions]
    edits = []
    if rename:
        edits.append("rename")
    if move:
        edits.append("move")
    if literal != 100:
        edits.append(f"value-{literal}")
    return {
        "id": "-".join(edits) or "original",
        "prompt": "\n".join([lines[0], *body, lines[-1]]),
        "expected": str(literal),
        "target": str(target),
    }


def examples() -> list[dict[str, str]]:
    """Cross name 59/41, position 59/27 and literal 100/101/955 on two files.

    The first record reproduces the file 27, distance 37 uncached prime. The
    unrenamed, unmoved 955 variant reproduces its follow-up as a fresh input.
    The replica changes the other 95 literals and keeps the same interventions.
    """
    case = next(c for c in cases(27) if c["kind"] == "37")
    original = [int(v) for v in re.findall(r"    return (\d+)", case["prime"])]
    pool = [v for v in range(100, 1000) if v not in _LITERALS]
    replica = random.Random(81_204_333).sample(pool, _SIZE)
    result = []
    for prefix, values in (("", original), ("replica-", replica)):
        for literal, move, rename in product(_LITERALS, (False, True), (False, True)):
            record = _variant(values, rename, move, literal)
            record["id"] = prefix + record["id"]
            result.append(record)
    return result


def heldout() -> Iterator[dict[str, str]]:
    """Yield 128 forced-100 and 128 random-target files, each seeded separately.

    All distractors and random targets are sampled without replacement from
    101 through 999. Every eight files include both strata in each position
    modulo four, so a repeating four-policy schedule cannot predict the stratum.
    Targets are uniform over two-digit identifiers 10 through 95.
    """
    schedule = random.Random(39_627_501)
    for batch in range(32):
        first = [True, True, False, False]
        schedule.shuffle(first)
        for offset, forced in enumerate(first + [not flag for flag in first]):
            index = 8 * batch + offset
            rng = random.Random(_HOLDOUT_SEED + index)
            target = rng.randrange(10, _SIZE)
            values = rng.sample(range(101, 1000), _SIZE)
            if forced:
                values[target] = 100
            yield {
                "id": f"heldout-{index:03d}",
                "prompt": render(values, target),
                "expected": str(values[target]),
                "target": str(target),
            }
