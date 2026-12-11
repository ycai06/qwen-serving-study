"""Small, frozen code-tracing holdout. Fixtures are read as text and never executed."""

from hashlib import sha256
from heapq import nsmallest
from pathlib import Path
from statistics import quantiles
from textwrap import dedent, indent

FIXTURES = Path(__file__).resolve().parent / "fixtures"
DIGESTS = {
    "statistics": "70813d0a717a31a03057206d3102a2f5d1b7c87bc2e9c421f07f1377d5eb737d",
    "textwrap": "f2e135596547119026ad9bb7b2d91d722018bd65c41bd6d3bcf0efc642be333c",
    "heapq": "1c155ee0fd9bc0cfc3a6d1f6beadda173c433a83a53a18eaa54700ec73e20ec6",
}


def cases() -> list[dict]:
    """Each pair shares the exact same source, then asks two different questions."""
    prompts = [
        (
            "statistics",
            "int(quantiles([32, 8, 20, 4, 16], n=4, method='inclusive')[1])",
            "16",
            "int(quantiles([31, 1, 9, 17, 5], n=4, method='exclusive')[2])",
            "24",
        ),
        (
            "textwrap",
            r"len(dedent('  hi\n    up\n'))",
            "8",
            r"len(indent(dedent('  abc\n    x\n  \n  end'), '> '))",
            "18",
        ),
        (
            "heapq",
            "sum(nsmallest(3, [8, 2, 11, 4, 9, 3]))",
            "9",
            "sum(nsmallest(3, [-7, 4, -2, 2, 5, -4], key=abs))",
            "4",
        ),
    ]
    pairs = []
    for name, prime, before, follow, after in prompts:
        source = (FIXTURES / f"{name}.py.txt").read_text(encoding="utf-8")
        if sha256(source.encode()).hexdigest() != DIGESTS[name]:
            raise ValueError(f"Source excerpt changed: {name}")
        prefix = (
            "Read this Python standard library excerpt. Assume its module's helpers "
            "are available. Reply with only the integer value of the expression.\n"
            f"```python\n{source}```\nExpression: "
        )
        pairs.append(
            {
                "id": name,
                "prime": prefix + prime,
                "prime_expected": before,
                "follow": prefix + follow,
                "expected": after,
            }
        )
    return pairs


if __name__ == "__main__":
    # Call trusted standard library implementations directly. No eval of prompts or model output.
    actual = {
        "statistics": (
            int(quantiles([32, 8, 20, 4, 16], n=4, method="inclusive")[1]),
            int(quantiles([31, 1, 9, 17, 5], n=4, method="exclusive")[2]),
        ),
        "textwrap": (
            len(dedent("  hi\n    up\n")),
            len(indent(dedent("  abc\n    x\n  \n  end"), "> ")),
        ),
        "heapq": (
            sum(nsmallest(3, [8, 2, 11, 4, 9, 3])),
            sum(nsmallest(3, [-7, 4, -2, 2, 5, -4], key=abs)),
        ),
    }
    for pair in cases():
        name = pair["id"]
        expected = (int(pair["prime_expected"]), int(pair["expected"]))
        if actual[name] != expected:
            raise ValueError(f"{name}: expected {expected}, computed {actual[name]}")
        print(f"{name}: verified excerpt and both labels {expected}")
