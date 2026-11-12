"""The shared development split and its aggregate audit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from arena.data import LABEL_COLUMNS, labels_from_one_hot, prompt_groups
from arena.splits import make_group_folds, make_hash_group_holdout


@dataclass(frozen=True)
class DevelopmentSplit:
    holdout: np.ndarray
    groups: np.ndarray
    # Labels and folds use development coordinates, excluding all holdout rows.
    labels: np.ndarray
    folds: np.ndarray


def make_development_split(
    train: pd.DataFrame,
    *,
    holdout_fraction: float,
    split_salt: str,
    development_folds: int,
    seed: int,
) -> DevelopmentSplit:
    groups = prompt_groups(train["prompt"])
    holdout = make_hash_group_holdout(groups, fraction=holdout_fraction, salt=split_salt)
    if len(set(groups[~holdout])) < development_folds:
        raise ValueError("too few development prompt groups for the locked fold count")
    labels = labels_from_one_hot(train.iloc[~holdout])
    folds = make_group_folds(
        groups[~holdout], labels, n_splits=development_folds, seed=seed,
    )
    return DevelopmentSplit(holdout, groups, labels, folds)


def _partition_summary(groups: set[str], labels: np.ndarray) -> dict[str, object]:
    counts = np.bincount(labels, minlength=len(LABEL_COLUMNS))
    return {
        "rows": len(labels),
        "prompt_groups": len(groups),
        "class_counts": dict(zip(LABEL_COLUMNS, counts.tolist(), strict=True)),
        "class_fractions": dict(
            zip(LABEL_COLUMNS, (counts / len(labels)).tolist(), strict=True)
        ) if len(labels) else None,
        "all_classes_present": bool(counts.all()),
    }


def audit_development_split(
    train: pd.DataFrame, split: DevelopmentSplit, *, development_folds: int,
) -> dict[str, object]:
    """Report partition counts and group intersections without scoring a model."""
    dev_groups = split.groups[~split.holdout]
    holdout_groups = set(split.groups[split.holdout])
    holdout_labels = labels_from_one_hot(train.iloc[split.holdout])
    holdout = _partition_summary(holdout_groups, holdout_labels)
    holdout_overlap = len(set(dev_groups) & holdout_groups)
    passed = bool(holdout["all_classes_present"]) and holdout_overlap == 0

    folds = []
    for fold in range(development_folds):
        validate = split.folds == fold
        fit_groups = set(dev_groups[~validate])
        validation_groups = set(dev_groups[validate])
        fit = _partition_summary(fit_groups, split.labels[~validate])
        validation = _partition_summary(validation_groups, split.labels[validate])
        overlap = len(fit_groups & validation_groups)
        passed = (
            passed and overlap == 0
            and bool(fit["all_classes_present"])
            and bool(validation["all_classes_present"])
        )
        folds.append({
            "fold": fold,
            "fit": fit,
            "validation": validation,
            "overlapping_prompt_groups": overlap,
        })
    return {
        "passed": passed,
        "development": _partition_summary(set(dev_groups), split.labels),
        "final_holdout": holdout,
        "actual_holdout_fraction": len(holdout_labels) / len(train),
        "development_holdout_overlapping_prompt_groups": holdout_overlap,
        "folds": folds,
    }
