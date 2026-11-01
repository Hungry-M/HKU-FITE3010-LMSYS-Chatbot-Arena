"""Validate a submission against the Kaggle sample submission."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arena.submission import validate_submission  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    submission = pd.read_csv(args.submission)
    sample = pd.read_csv(args.sample)

    validate_submission(submission, sample["id"])
    print(
        f"Submission is valid: {len(submission):,} rows, "
        f"{args.submission.stat().st_size / 1024 / 1024:.2f} MiB"
    )


if __name__ == "__main__":
    main()
