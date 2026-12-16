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
        + (ROOT / "results/flip.sha256").read_text().splitlines()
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
        ["flip_bisect_report.py", "--check"],
        ["flip_control_report.py", "--check"],
        ["flip_edge_report.py", "--check"],
        ["flip_flag.py", "--check"],
        ["flip_fusion_report.py", "--check"],
        ["flip_generalize_report.py", "--check"],
        ["flip_input_report.py", "--check"],
        ["flip_layers.py", "--check"],
        ["flip_mmq_report.py", "--check"],
        ["flip_patch_report.py", "--check"],
        ["flip_router_report.py", "--check"],
        ["flip_scalar.py", "--check"],
        ["flip_identity.py", "--check"],
        ["flip_stress_report.py", "--check"],
        ["flip_figure.py", "--check"],
        ["flip_kv16.py", "--check"],
        ["flip_validation_report.py", "--check"],
        ["flip_windows_report.py", "--check"],
        ["-m", "unittest", "discover", "-s", "tests"],
    ]:
        subprocess.run([sys.executable, *args], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
