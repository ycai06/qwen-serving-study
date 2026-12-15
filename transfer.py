"""Exploratory integer-graded tasks using the archived CPython source excerpts."""

import random
from heapq import nsmallest
from statistics import quantiles
from textwrap import dedent, indent

import holdout
from format_probe import INTEGER
from placement import arguments, cases, collect

MODULES = ("statistics", "heapq", "textwrap")


def expression(rng, module):
    if module == "statistics":
        values = rng.sample(range(1, 51), 5)
        index = rng.randrange(3)
        prompt = f"int(quantiles({values}, n=4, method='inclusive')[{index}])"
        return prompt, str(int(quantiles(values, n=4, method="inclusive")[index]))
    if module == "heapq":
        values = rng.sample(range(-15, 26), 6)
        count = rng.choice((2, 3))
        return f"sum(nsmallest({count}, {values}))", str(sum(nsmallest(count, values)))
    if module != "textwrap":
        raise ValueError(module)
    pad = " " * rng.randint(1, 4)
    value = (
        pad
        + "x" * rng.randint(1, 9)
        + "\n"
        + pad
        + " " * rng.randint(0, 3)
        + "y" * rng.randint(1, 9)
        + "\n"
    )
    return f"len(indent(dedent({value!r}), '> '))", str(
        len(indent(dedent(value), "> "))
    )


def tasks(block):
    rng = random.Random(183941 + block)
    result = [next(c for c in cases(27) if c["kind"] == "37")]
    for fixture in holdout.cases():
        module = fixture["id"]
        prefix = fixture["prime"].rsplit("Expression: ", 1)[0] + "Expression: "
        before, old = expression(rng, module)
        after, expected = expression(rng, module)
        while old == expected:
            after, expected = expression(rng, module)
        result.append(
            {
                "kind": module,
                "prime": prefix + before,
                "follow": prefix + after,
                "prime_expected": old,
                "expected": expected,
                "grammar": INTEGER,
            }
        )
    rng.shuffle(result)
    return result


if __name__ == "__main__":
    collect(arguments(), tasks, all_controls=True)
