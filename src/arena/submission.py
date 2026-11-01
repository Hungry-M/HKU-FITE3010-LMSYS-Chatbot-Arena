"""Submission schema and probability validation."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

ID_COLUMN = "id"
PROBABILITY_COLUMNS = (
    "winner_model_a",
    "winner_model_b",
    "winner_tie",
)
REQUIRED_COLUMNS = (ID_COLUMN, *PROBABILITY_COLUMNS)


def validate_submission(
    frame: pd.DataFrame,
    expected_ids: Iterable[object] | None = None,
    *,
    atol: float = 1e-5,
) -> None:
    """Raise a ValueError when a submission is not valid.

    The Kaggle sample submission defines the expected columns and IDs. The
    probability check is intentionally stricter than the evaluator so malformed
    files fail locally before they consume a leaderboard submission.
    """

    missing = [name for name in REQUIRED_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing submission columns: {missing}")

    if frame[ID_COLUMN].isna().any():
        raise ValueError("Submission contains a missing id")
    if frame[ID_COLUMN].duplicated().any():
        duplicate_ids = frame.loc[frame[ID_COLUMN].duplicated(), ID_COLUMN].head(5)
        raise ValueError(f"Submission contains duplicate ids: {duplicate_ids.tolist()}")

    probabilities = frame.loc[:, PROBABILITY_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    if probabilities.isna().any().any():
        raise ValueError("Submission probabilities must be numeric")
    if not np.isfinite(probabilities.to_numpy()).all():
        raise ValueError("Submission probabilities must be finite")
    if (probabilities.to_numpy() < 0).any():
        raise ValueError("Submission probabilities must be non-negative")

    row_sums = probabilities.sum(axis=1).to_numpy()
    if not np.allclose(row_sums, 1.0, atol=atol, rtol=0.0):
        bad_rows = np.flatnonzero(~np.isclose(row_sums, 1.0, atol=atol, rtol=0.0))
        preview = bad_rows[:5].tolist()
        raise ValueError(
            f"Submission rows must sum to one within {atol}; bad row indexes: {preview}"
        )

    if expected_ids is not None:
        expected = pd.Index(pd.Series(expected_ids, dtype=object).astype(str))
        actual = pd.Index(frame[ID_COLUMN].astype(str))
        if expected.duplicated().any():
            raise ValueError("Expected submission IDs contain duplicates")
        if len(expected) != len(actual):
            raise ValueError(
                f"Expected {len(expected)} rows, received {len(actual)} rows"
            )
        if set(expected) != set(actual):
            missing_ids = expected.difference(actual).tolist()[:5]
            extra_ids = actual.difference(expected).tolist()[:5]
            raise ValueError(
                "Submission IDs do not match the sample submission; "
                f"missing={missing_ids}, extra={extra_ids}"
            )
