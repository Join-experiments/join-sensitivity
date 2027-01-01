"""Run offline checks for the paper from a clean extraction."""

from pathlib import Path
from time import perf_counter
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CHECKS = {
    "paper": ("paper_checks",),
    "scores": (
        "calibrate",
        "extra/horizons",
        "capacity",
        "keys/certify",
        "extra/score_scale",
        "extra/diagnostic",
        "extra/pathbench",
        "paired",
        "review_checks",
    ),
    "proofs": (
        "audit_graph",
        "audit_structure",
        "audit_closure",
        "attack_pivots",
        "attack_loss",
        "mixed",
        "extra/claims",
        "catalogue",
    ),
    "path": ("path_merge", "keys/terminal", "keys/tiny", "keys/keyed", "smooth_path"),
    "cycles": ("cycle_checks", "cycle_scores", "degree_shortcut", "direct"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=CHECKS, help="Run just this set of checks.")
    args = parser.parse_args()
    groups = [args.group] if args.group else CHECKS
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8", OPENBLAS_NUM_THREADS="1")
    if not __debug__:
        parser.error("Use Python without -O. These tests need assertions.")
    count = 0
    for group in groups:
        for name in CHECKS[group]:
            print(f"\nRunning {name}", flush=True)
            start = perf_counter()
            subprocess.run(
                [sys.executable, "-B", f"artifact/{name}.py"],
                env=env,
                cwd=ROOT,
                check=True,
            )
            count += 1
            print(f"Passed {name} in {perf_counter() - start:.2f} s", flush=True)
    print(f"\n{count} checks passed.")


if __name__ == "__main__":
    main()
