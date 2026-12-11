"""Deterministic edits with known answers and a separate CPython transfer check."""

import random

import holdout

SEED = 623109
BLOCKS = 2
ARMS = {
    "stock-512": (512, "stock"),
    "stock-256": (256, "stock"),
    "stock-128": (128, "stock"),
    "replace-512": (512, "replace"),
    "extra-512": (512, "extra"),
}


def render(target, entries):
    prefix = "Read the Python source. Return only the integer from the requested function.\n"
    source = "\n".join(f"def item_{i}():\n    return {v}" for i, v in enumerate(entries[:48]))
    return prefix + source + f"\nWhat does item_{target}() return?"


def tasks(block):
    rng = random.Random(SEED + block)
    items = []
    # Values are independent of the index. Six edits change a return value
    # in place, leaving the question identical and the old answer obsolete.
    for kind, positions in [
        ("suffix", [2, 19, 34, 47]),
        ("medium", [27, 31, 36]),
        ("edit", [1, 24, 47]),
    ]:
        for position in positions:
            values = rng.sample(range(100, 1000), 49)
            index = (position + block) % 48 if kind == "suffix" else position
            original = index if kind == "edit" else (index + 7) % 48
            old = values[original]
            prime = render(original, values)
            if kind in {"medium", "edit"}:
                # A medium edit changes both the question and earlier code.
                values[index] = values[-1]
            items.append(
                dict(
                    id=f"{kind}-{block}-{index}",
                    kind=kind,
                    prime=prime,
                    follow=render(index, values),
                    prime_expected=str(old),
                    expected=str(values[index]),
                )
            )
    for case in holdout.cases()[block::BLOCKS]:
        items.append(dict(case, kind="cpython"))
    rng.shuffle(items)
    return items


def schedule():
    order = list(ARMS)
    random.Random(SEED).shuffle(order)
    for block in range(BLOCKS):
        for arm in order if block == 0 else reversed(order):
            yield block, arm
