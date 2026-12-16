"""Verify mask assignments and report first-layer intervention results."""

import argparse
import json
from pathlib import Path

from flip_bench import ROOT, examples
from flip_bisect_report import load_config, validate_request
from flip_windows import REGIONS, WIDTH
from report import require

ARCHIVE = ROOT / "results/flip/windows"
REPORT = ROOT / "docs/flip-windows.md"


def load(path):
    config = load_config(path, "windows")
    if path.resolve() == ARCHIVE.resolve():
        reference = json.loads((ROOT / "results/flip/swaps/config.json").read_text())
        require(
            config["hashes"] == reference["hashes"],
            "Archived intervention build mismatch",
        )
    case = examples()[0]
    data = {}
    with (path / "rows.jsonl").open() as f:
        for policy in ("stock", "extra"):
            batches = [13, 852, 512, 4] if policy == "stock" else [13, 852, 448, 64, 4]
            for name in WIDTH:
                for mask in range(32):
                    r = json.loads(next(f, "null"))
                    require(
                        r
                        and type(r["mask"]) is int
                        and (r["policy"], r["tensor"], r["mask"])
                        == (policy, name, mask),
                        "Wrong intervention",
                    )
                    validate_request(r, case, batches)
                    data[policy, name, mask] = r
        require(next(f, None) is None, "Extra rows")
    return data


def summarize(path):
    rows = load(path)
    lines = [
        "# Which first-layer rows can change the decision?",
        "",
        (
            "We transferred values between the stock and extra schedules at one tensor per request. "
            "Each intervention writes the recipient’s own baseline outside the named windows. "
            "For every run, the collector compared the incoming tensor with the recipient’s original "
            "dump byte for byte. Generation stopped after one token. A change to 1 does not prove the "
            "complete answer would be 100."
        ),
        "",
        (
            "The first three windows match the observed changes in column tile membership. D covers "
            "the separately batched 64 tokens, and E covers the final four. Prompt indices start at "
            "zero. The intervals are inclusive."
        ),
        "",
    ]
    letters = "ABCDE"
    for letter, (a, b) in zip(letters, REGIONS, strict=True):
        lines.append(f"- {letter} covers {a}–{b - 1}.")
    lines.extend(
        [
            "",
            (
                "Cells give the emitted token followed by the raw score of 1 minus that of 5. "
                "The three columns swap the projected attention output, the layer residual and "
                "the expert router logits respectively. A blank intervention uses the original "
                "values. The 32 combinations reuse one prompt."
            ),
            "",
        ]
    )
    for policy in ("stock", "extra"):
        lines.extend(
            [
                f"## Recipient {policy}",
                "",
                "| Windows | Projection | Residual | Router |",
                "|---|---:|---:|---:|",
            ]
        )
        for mask in range(32):
            cells = [
                "".join(c for i, c in enumerate(letters) if mask & (1 << i)) or "None"
            ]
            for name in WIDTH:
                r = rows[policy, name, mask]
                gap = r["raw"][0] - r["raw"][1]
                cells.append(f"`{r['answer']}` ({gap:+.3f})")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ARCHIVE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = summarize(args.input)
    if args.check:
        require(text == REPORT.read_text(), "Stale windows report")
    elif args.input == ARCHIVE:
        REPORT.write_text(text)
    else:
        print(text, end="")
