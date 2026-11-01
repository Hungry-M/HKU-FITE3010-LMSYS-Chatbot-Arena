"""Lightweight baselines used to verify the submission pipeline."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from arena.submission import ID_COLUMN, PROBABILITY_COLUMNS, validate_submission


def make_prior_submission(
    train: pd.DataFrame,
    test: pd.DataFrame,
    label_columns: Sequence[str] = PROBABILITY_COLUMNS,
) -> pd.DataFrame:
    """Return test predictions equal to the training class priors."""

    missing_train = [name for name in label_columns if name not in train.columns]
    if missing_train:
        raise ValueError(f"Training data is missing label columns: {missing_train}")
    if ID_COLUMN not in test.columns:
        raise ValueError(f"Test data is missing the {ID_COLUMN!r} column")
    if test[ID_COLUMN].duplicated().any():
        raise ValueError("Test data contains duplicate IDs")

    labels = train.loc[:, label_columns].apply(pd.to_numeric, errors="coerce")
    if labels.isna().any().any():
        raise ValueError("Training labels contain missing or non-numeric values")
    if (labels.to_numpy() < 0).any() or not np.isfinite(labels.to_numpy()).all():
        raise ValueError("Training labels must be finite and non-negative")

    priors = labels.mean(axis=0).to_numpy(dtype=float)
    if not np.isclose(priors.sum(), 1.0):
        raise ValueError("Training class priors must sum to one")

    submission = pd.DataFrame(
        np.tile(priors, (len(test), 1)),
        columns=list(label_columns),
    )
    submission.insert(0, ID_COLUMN, test[ID_COLUMN].to_numpy())
    validate_submission(submission, test[ID_COLUMN])
    return submission
