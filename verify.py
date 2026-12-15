"""Offline entry point. Python standard library only, no model or network required."""

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    for line in (
        (ROOT / "results/checkpoints/SHA256SUMS").read_text().splitlines()
        + (ROOT / "results/cpu/SHA256SUMS").read_text().splitlines()
        + (ROOT / "results/placement-study.sha256").read_text().splitlines()
    ):
        expected, path = line.split(maxsplit=1)
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Artifact changed: {path}")
    for args in [
        ["analysis.py", "--check"],
        ["layout_bench.py", "--replay-archive", "--dry-run"],
        ["holdout.py"],
        ["report.py", "--check"],
        ["diagnostics.py", "--check"],
        ["cpu_report.py", "--check"],
        ["hybrid_report.py", "--check"],
        ["hybrid_figure.py", "--check"],
        ["placement_report.py", "--check"],
        ["placement_uncertainty.py", "--check"],
        ["transfer_report.py", "--check"],
        ["-m", "unittest", "discover", "-s", "tests"],
    ]:
        subprocess.run([sys.executable, *args], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
