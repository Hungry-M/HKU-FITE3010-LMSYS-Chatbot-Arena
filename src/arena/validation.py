"""Strict outer-split evaluation of post-hoc calibration.

The feature matrix must be built without labels or fitted preprocessing. Put
any learned preprocessing inside ``model_factory`` so every fit is isolated.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Literal, Protocol

import numpy as np
import pandas as pd

from arena.calibration import (
    apply_temperature,
    apply_temperature_and_prior_blend,
    fit_temperature,
    fit_temperature_and_prior_blend,
)
from arena.metrics import multiclass_accuracy, multiclass_log_loss
from arena.splits import make_group_folds


class ProbabilityModel(Protocol):
    classes_: np.ndarray

    def fit(self, features: object, labels: np.ndarray) -> "ProbabilityModel": ...

    def predict_proba(self, features: object) -> np.ndarray: ...


def _take_rows(features: np.ndarray | pd.DataFrame, indices: np.ndarray) -> object:
    if isinstance(features, pd.DataFrame):
        return features.iloc[indices]
    return features[indices]


def _ordered_probabilities(model: ProbabilityModel, features: object) -> np.ndarray:
    classes = np.asarray(model.classes_, dtype=int)
    if classes.shape != (3,) or set(classes) != {0, 1, 2}:
        raise ValueError("each fitted model must contain classes 0, 1, and 2")
    probabilities = np.asarray(model.predict_proba(features), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != 3:
        raise ValueError("predict_proba must return three columns")
    ordered = np.empty_like(probabilities)
    ordered[:, classes] = probabilities
    if (
        not np.isfinite(ordered).all()
        or (ordered < 0).any()
        or not np.allclose(ordered.sum(axis=1), 1.0, atol=1e-6)
    ):
        raise ValueError("predict_proba returned invalid probabilities")
    return ordered


def evaluate_nested_calibration_split(
    features: np.ndarray | pd.DataFrame,
    labels: Sequence[int],
    groups: Sequence[str],
    train_indices: Sequence[int],
    validation_indices: Sequence[int],
    model_factory: Callable[[], ProbabilityModel],
    *,
    inner_splits: int = 5,
    seed: int = 42,
    calibration: Literal["temperature_and_prior", "temperature"] = "temperature_and_prior",
    validation_subsets: Mapping[str, np.ndarray] | None = None,
) -> dict[str, object]:
    """Score raw and calibrated models on a disjoint outer validation split.

    Inner OOF models and calibration parameters use only ``train_indices``.
    The outer validation labels are accessed solely for final scoring. This
    returns aggregate metrics, never row-level predictions. For a prospective
    holdout, freeze the group split before using this function for selection.
    """

    labels = np.asarray(labels, dtype=int)
    groups = np.asarray(groups, dtype=object)
    train_indices = np.asarray(train_indices, dtype=int)
    validation_indices = np.asarray(validation_indices, dtype=int)
    if labels.ndim != 1 or groups.ndim != 1 or len(labels) != len(groups):
        raise ValueError("labels and groups must be aligned one-dimensional arrays")
    if len(features) != len(labels):
        raise ValueError("features and labels must be aligned")
    if train_indices.ndim != 1 or validation_indices.ndim != 1:
        raise ValueError("split indices must be one-dimensional")
    if not len(train_indices) or not len(validation_indices):
        raise ValueError("outer training and validation partitions must be non-empty")
    if (
        len(np.unique(train_indices)) != len(train_indices)
        or len(np.unique(validation_indices)) != len(validation_indices)
    ):
        raise ValueError("split indices must not contain duplicates")
    if (
        (train_indices < 0).any()
        or (validation_indices < 0).any()
        or (train_indices >= len(labels)).any()
        or (validation_indices >= len(labels)).any()
    ):
        raise ValueError("split indices are out of range")
    if np.intersect1d(train_indices, validation_indices).size:
        raise ValueError("outer training and validation indices overlap")
    if set(groups[train_indices]) & set(groups[validation_indices]):
        raise ValueError("prompt groups cross the outer split")
    if set(np.unique(labels[train_indices])) != {0, 1, 2}:
        raise ValueError("outer training must contain labels 0, 1, and 2")
    if len(np.unique(groups[train_indices])) < inner_splits:
        raise ValueError("outer training has too few groups for inner folds")
    if calibration not in ("temperature_and_prior", "temperature"):
        raise ValueError("unknown calibration method")

    inner_folds = make_group_folds(
        groups[train_indices], labels[train_indices],
        n_splits=inner_splits, seed=seed,
    )
    inner_oof = np.empty((len(train_indices), 3), dtype=float)
    for inner_fold in range(inner_splits):
        inner_fit = train_indices[inner_folds != inner_fold]
        inner_validation_mask = inner_folds == inner_fold
        inner_validation = train_indices[inner_validation_mask]
        model = model_factory().fit(
            _take_rows(features, inner_fit), labels[inner_fit]
        )
        inner_oof[inner_validation_mask] = _ordered_probabilities(
            model, _take_rows(features, inner_validation)
        )

    train_labels = labels[train_indices]
    prior_weight = None
    if calibration == "temperature":
        temperature = fit_temperature(inner_oof, train_labels)
    else:
        prior = np.bincount(train_labels, minlength=3) / len(train_labels)
        temperature, prior_weight = fit_temperature_and_prior_blend(inner_oof, train_labels, prior)
    final_model = model_factory().fit(
        _take_rows(features, train_indices), train_labels
    )
    raw = _ordered_probabilities(
        final_model, _take_rows(features, validation_indices)
    )
    if prior_weight is None:
        calibrated = apply_temperature(raw, temperature)
    else:
        calibrated = apply_temperature_and_prior_blend(raw, temperature, prior_weight, prior)
    validation_labels = labels[validation_indices]
    result: dict[str, object] = {
        "train_rows": int(len(train_indices)),
        "validation_rows": int(len(validation_indices)),
        "inner_splits": int(inner_splits),
        "temperature": float(temperature),
        "inner_oof_log_loss": multiclass_log_loss(train_labels, inner_oof),
        "raw_log_loss": multiclass_log_loss(validation_labels, raw),
        "calibrated_log_loss": multiclass_log_loss(validation_labels, calibrated),
        "raw_accuracy": multiclass_accuracy(validation_labels, raw),
        "calibrated_accuracy": multiclass_accuracy(validation_labels, calibrated),
    }
    if prior_weight is not None:
        result["prior_weight"] = float(prior_weight)
    if validation_subsets is not None:
        subsets = {}
        for name, mask in validation_subsets.items():
            mask = np.asarray(mask)
            if mask.shape != validation_labels.shape or mask.dtype != bool:
                raise ValueError("subsets must be boolean masks aligned to outer validation rows")
            subset_labels = validation_labels[mask]
            subsets[name] = {
                "rows": len(subset_labels),
                "raw_log_loss": multiclass_log_loss(subset_labels, raw[mask]) if mask.any() else None,
                "calibrated_log_loss": (
                    multiclass_log_loss(subset_labels, calibrated[mask]) if mask.any() else None
                ),
                "raw_accuracy": multiclass_accuracy(subset_labels, raw[mask]) if mask.any() else None,
                "calibrated_accuracy": (
                    multiclass_accuracy(subset_labels, calibrated[mask]) if mask.any() else None
                ),
            }
        result["subsets"] = subsets
    return result
