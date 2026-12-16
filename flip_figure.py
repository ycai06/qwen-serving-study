"""Generate the selected prompt's schedule-by-policy answer grid."""

import argparse
from pathlib import Path

from flip_stress import POLICIES, SPLITS
from flip_stress_report import ARCHIVE, answer, load
from report import require

OUTPUT = Path(__file__).resolve().parent / "docs/flip-schedules.svg"


def render():
    data = load(ARCHIVE)
    labels = ("Stock", "Whole tiles", "F16 values", "Both")
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 270" role="img" aria-labelledby="title desc">',
        '<title id="title">Which schedules return 59?</title>',
        '<desc id="desc">Columns show tested split offsets in order, with the unmodified schedule first. White squares mark 59 and gray dots mark 100. Read the full table in flip-stress.md.</desc>',
        '<rect width="1040" height="270" rx="10" fill="#0D0D0D"/>',
        '<g fill="#FFFFFF" font-family="sans-serif" font-size="16">',
        '<text x="20" y="32" font-weight="bold">Where does the answer change?</text>',
        '<rect x="740" y="20" width="13" height="13" fill="#FFFFFF"/><text x="762" y="32">59</text>',
        '<circle cx="829" cy="26" r="3" fill="#808080"/><text x="840" y="32">100</text>',
        '<text x="1016" y="81" text-anchor="end">Correct</text>',
        '<text x="20" y="81">Offset</text>',
    ]
    for j, split in enumerate(SPLITS):
        x = 151 + 18 * j
        label = split or "none"
        parts.append(
            f'<text transform="translate({x + 4},83) rotate(-90)" font-size="13" font-family="monospace">{label}</text>'
        )
    for i, (key, label) in enumerate(zip(POLICIES, labels, strict=True)):
        y = 106 + 33 * i
        parts.append(f'<text x="20" y="{y + 5}">{label}</text>')
        correct = 0
        for j, split in enumerate(SPLITS):
            x = 151 + 18 * j
            value = answer(data["original", key, split])
            require(value in ("100", "59"), "Unexpected answer in grid")
            if value == "100":
                correct += 1
                parts.append(f'<circle cx="{x}" cy="{y}" r="3" fill="#808080"/>')
            else:
                parts.append(
                    f'<rect x="{x - 7}" y="{y - 7}" width="14" height="14" rx="1"/>'
                )
        parts.append(
            f'<text x="1016" y="{y + 5}" text-anchor="end" font-family="monospace">{correct}/45</text>'
        )
    parts.extend(
        [
            '<text x="20" y="249" font-size="14">Offset counts tokens remaining after the added split. Each column is one schedule on the same prompt.</text>',
            "</g></svg>",
            "",
        ]
    )
    return "\n".join(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        require(OUTPUT.read_text() == render(), "Stale schedule grid")
    else:
        OUTPUT.write_text(render())
