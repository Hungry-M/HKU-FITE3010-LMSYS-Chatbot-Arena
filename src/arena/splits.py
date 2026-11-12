"""Prompt-grouped cross-validation splits."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def make_hash_group_holdout(
    groups: Sequence[str],
    *,
    fraction: float,
    salt: str,
) -> np.ndarray:
    """Assign whole prompt groups to a prospective, reproducible holdout.

    Record ``fraction`` and ``salt`` before evaluating future models. This
    split cannot retroactively make earlier experiments independent, and it
    should not be regenerated after inspecting holdout performance.
    """

    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be between zero and one")
    if not isinstance(salt, str) or not salt:
        raise ValueError("salt must be a non-empty string")
    groups = np.asarray(groups, dtype=object)
    if groups.ndim != 1 or len(groups) < 2:
        raise ValueError("groups must be a one-dimensional array with at least two rows")
    if any(not isinstance(group, str) or not group for group in groups):
        raise ValueError("group keys must be non-empty strings")

    threshold = int(fraction * (1 << 64))
    group_choices: dict[str, bool] = {}
    holdout = np.empty(len(groups), dtype=bool)
    for index, group in enumerate(groups):
        if group not in group_choices:
            digest = hashlib.sha256(f"{salt}\0{group}".encode("utf-8")).digest()
            group_choices[group] = int.from_bytes(digest[:8], "big") < threshold
        holdout[index] = group_choices[group]
    if not holdout.any() or holdout.all():
        raise ValueError("hash split produced an empty training or holdout partition")
    return holdout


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
