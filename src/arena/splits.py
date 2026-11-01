"""Prompt-grouped cross-validation splits."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def make_group_folds(
    groups: Sequence[object],
    labels: Sequence[int],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Assign each row to one stratified, prompt-grouped fold.

    A normalized prompt is expected as the group key. Stratification is applied
    to the outcome label, while all rows sharing a prompt remain in one fold.
    """

    groups = np.asarray(groups, dtype=object)
    labels = np.asarray(labels, dtype=int)
    if groups.ndim != 1 or labels.ndim != 1:
        raise ValueError("groups and labels must be one-dimensional")
    if len(groups) != len(labels):
        raise ValueError("groups and labels must have the same length")
    if len(groups) < n_splits:
        raise ValueError("not enough samples for the requested number of folds")
    if n_splits < 2:
        raise ValueError("n_splits must be at least two")
    if any(group is None for group in groups):
        raise ValueError("groups must not contain missing values")

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    folds = np.full(len(labels), -1, dtype=int)
    for fold_index, (_, validation_index) in enumerate(
        splitter.split(np.zeros(len(labels)), labels, groups)
    ):
        folds[validation_index] = fold_index

    if (folds < 0).any():
        raise ValueError("some rows were not assigned to a fold")

    group_to_fold: dict[object, int] = {}
    for group, fold_index in zip(groups, folds, strict=True):
        previous = group_to_fold.setdefault(group, int(fold_index))
        if previous != fold_index:
            raise ValueError(f"group {group!r} leaked across folds")

    return folds
