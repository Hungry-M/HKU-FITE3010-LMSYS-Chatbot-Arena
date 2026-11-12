"""Evaluate LightGBM calibration on a group-disjoint outer holdout.

Freeze the holdout fraction and salt before inspecting its metrics. Earlier
experiments on these rows cannot be made prospectively independent by this split.
Only aggregate metrics are printed or optionally written to JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
for source_dir in (ROOT_DIR, ROOT_DIR / "src"):
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))

from arena.data import labels_from_one_hot, prompt_groups  # noqa: E402
from arena.splits import make_hash_group_holdout  # noqa: E402
from arena.text_features import pair_features  # noqa: E402
from arena.validation import evaluate_nested_calibration_split  # noqa: E402
from scripts.train_lgbm_baseline import build_lgbm_classifier  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--holdout-fraction", type=float, default=0.2)
    parser.add_argument(
        "--split-salt", required=True,
        help="Previously frozen, non-empty salt for the canonical-prompt hash split",
    )
    parser.add_argument("--inner-splits", type=int, default=5)
    parser.add_argument("--trees", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--metrics-output", type=Path,
        help="Optional JSON path; only aggregate metrics are saved",
    )
    return parser.parse_args(argv)


def evaluate_lgbm_calibration(
    train: pd.DataFrame,
    *,
    holdout_fraction: float,
    split_salt: str,
    inner_splits: int = 5,
    trees: int = 500,
    seed: int = 42,
) -> dict[str, object]:
    """Fit LightGBM inside each fold and return aggregate outer metrics only."""

    if trees < 1:
        raise ValueError("trees must be positive")
    labels = labels_from_one_hot(train)
    groups = prompt_groups(train["prompt"])
    holdout = make_hash_group_holdout(
        groups, fraction=holdout_fraction, salt=split_salt,
    )
    features, feature_names = pair_features(
        train["prompt"], train["response_a"], train["response_b"],
    )
    metrics = evaluate_nested_calibration_split(
        features,
        labels,
        groups,
        np.flatnonzero(~holdout),
        np.flatnonzero(holdout),
        lambda: build_lgbm_classifier(trees=trees, seed=seed),
        inner_splits=inner_splits,
        seed=seed,
    )
    return {
        "kind": "lgbm_group_holdout_nested_calibration",
        "split": {
            "method": "sha256_canonical_prompt_group",
            "holdout_fraction": holdout_fraction,
            "salt": split_salt,
        },
        "model": {"n_estimators": trees, "seed": seed},
        "feature_count": len(feature_names),
        "metrics": metrics,
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    train = pd.read_csv(args.train_csv)
    result = evaluate_lgbm_calibration(
        train,
        holdout_fraction=args.holdout_fraction,
        split_salt=args.split_salt,
        inner_splits=args.inner_splits,
        trees=args.trees,
        seed=args.seed,
    )
    serialized = json.dumps(result, indent=2) + "\n"
    if args.metrics_output is not None:
        args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
