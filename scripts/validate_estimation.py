"""Compare label-free accuracy estimates with measured accuracy on demo datasets.

Usage:  python scripts/validate_estimation.py [--seed 0] [--out results.json]
Prints a Markdown table; every value is computed in this run.
"""

from __future__ import annotations

import argparse
import json
import platform

from ml_engine.performance.estimation_validation import run_validation


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    args = ap.parse_args()
    rows = run_validation(seed=args.seed)
    print(f"Python {platform.python_version()} on {platform.machine()}, seed {args.seed}\n")
    print(
        "| Dataset | Model | Scenario | Calibration (val. ECE) | Estimated | Measured | Error "
        "| In interval | Shift warning |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['dataset']} | {r['algorithm']} | {r['scenario']} | {r['calibration']} "
            f"({r['validation_ece']:.3f}) | {r['estimated']:.3f} | {r['measured']:.3f} | "
            f"{r['error']:+.3f} | {'yes' if r['within_interval'] else 'no'} | "
            f"{'yes' if r['warned_shift'] else 'no'} |"
        )
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(rows, fh, indent=2)


if __name__ == "__main__":
    main()
