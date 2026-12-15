"""Render the hybrid crossover SVG from archived timings."""

import argparse
from statistics import median
from xml.sax.saxutils import escape

from checkpoint_bench import FLAGS, ROOT
from cpu_report import load, paired
from cpu_sessions import MODES, POLICIES, SIZES
from hybrid_report import ARCHIVE

OUTPUT = ROOT / "docs/hybrid-crossover.svg"
INK = "#FFFFFF"
MUTED = "#808080"
GRID = "#303030"
BLACK = "#000000"


def medians():
    """Pair within order, average both orders per file, then take medians."""
    _, count, data = load(ARCHIVE, flags=FLAGS)
    result = {}
    for size in SIZES:
        for mode in MODES:
            runs = [
                paired(*(data[b, policy, size, mode] for policy in POLICIES))
                for b in range(2 * count)
            ]
            files = [
                [(x + y) / 2 for x, y in zip(a, b, strict=True)]
                for a, b in zip(runs[::2], runs[1::2], strict=True)
            ]
            result[size, mode] = [median(col) for col in zip(*files, strict=True)]
    return count, result


def label(x, y, value, size=18, anchor="start", color=INK, bold=False, mono=False):
    font = "monospace" if mono else "Arial, Helvetica, sans-serif"
    weight = 700 if bold else 400
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
        f'font-family="{font}" font-size="{size}" font-weight="{weight}">'
        f"{escape(str(value))}</text>"
    )


def series(points, mode):
    coords = " ".join(f"{x},{y}" for x, y in points)
    dash = ' stroke-dasharray="8 6"' if mode == "mixed" else ""
    yield (
        f'<polyline points="{coords}" fill="none" stroke="{INK}" '
        f'stroke-width="3" stroke-linejoin="round"{dash}/>'
    )
    for x, y in points:
        if mode == "mixed":
            yield (
                f'<rect x="{x - 6}" y="{y - 6}" width="12" height="12" '
                f'fill="{BLACK}" stroke="{INK}" stroke-width="2.5"/>'
            )
        else:
            yield f'<circle cx="{x}" cy="{y}" r="4.5" fill="{INK}"/>'


def ordinate(value):
    if not -1 <= value <= 2:
        raise ValueError("Cumulative savings exceed the fixed axis limits")
    return round(402 - 94 * value, 2)


def render():
    count, values = medians()
    title = "When does the extra checkpoint pay off?"
    subtitle = (
        "Median cumulative seconds saved on the RTX 5080 with CPU offload. "
        "Above zero favors the extra checkpoint."
    )
    parts = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="610" '
            'viewBox="0 0 1180 610" role="img" aria-labelledby="title description">'
        ),
        f'<title id="title">{title}</title>',
        (
            f'<desc id="description">{subtitle} Solid lines show unchanged files. '
            "Dashed lines show edits to a middle function on request 4 and the "
            "penultimate function on request 6.</desc>"
        ),
        f'<rect width="1180" height="610" fill="{BLACK}"/>',
        label(36, 52, title, 34, bold=True),
        label(36, 88, subtitle, 19),
        *series([(36, 130), (61, 130), (86, 130)], "lookup"),
        label(102, 137, "Unchanged file", 19),
        *series([(292, 130), (317, 130), (342, 130)], "mixed"),
        label(362, 137, "Edits on requests 4 and 6", 19),
        label(
            1144, 137, f"{count} files per size · Both policy orders", 18, "end", MUTED
        ),
    ]
    for panel, size in enumerate(SIZES):
        left = 80 + 368 * panel
        parts.append(label(left, 185, f"{size} functions", 22, bold=True))
        for tick in (-1, 0, 1, 2):
            y = ordinate(tick)
            color = GRID if tick else MUTED
            parts.append(
                f'<path d="M{left} {y}h270" stroke="{color}" stroke-width="1.5"/>'
            )
            if panel == 0:
                text = f"{tick:+d}" if tick else "0"
                parts.append(label(left - 18, y + 6, text, 18, "end", mono=True))
        for request in range(7):
            parts.append(
                label(left + request * 45, 531, request + 1, 18, "middle", mono=True)
            )
        # Draw the smaller solid points last so coincident lines remain visible.
        for mode in ("mixed", "lookup"):
            curve = values[size, mode]
            summary = ", ".join(f"{v:+.2f}" for v in curve)
            parts.append(
                f"<g><title>{size} functions, {mode}, seconds · {summary}</title>"
            )
            points = [(left + i * 45, ordinate(v)) for i, v in enumerate(curve)]
            parts.extend(series(points, mode))
            parts.append(
                label(left + 282, points[-1][1] + 6, f"{curve[-1]:+.2f}", 18, mono=True)
            )
            parts.append("</g>")
    parts.extend(
        [
            label(
                590,
                579,
                "Request number · The first request starts uncached",
                19,
                "middle",
            ),
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Check the archived SVG without writing"
    )
    args = parser.parse_args()
    svg = render()
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text(encoding="utf-8") != svg:
            raise SystemExit("Hybrid figure is stale. Run python3 hybrid_figure.py")
    else:
        OUTPUT.write_text(svg, encoding="utf-8")
