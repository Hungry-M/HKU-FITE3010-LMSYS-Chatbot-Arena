"""Evaluation metrics used by prototypes and real experiments."""

from __future__ import annotations

import numpy as np


def _validate_inputs(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=float)

    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if probabilities.ndim != 2 or probabilities.shape[1] != 3:
        raise ValueError("probabilities must have shape (n_samples, 3)")
    if len(labels) != len(probabilities):
        raise ValueError("labels and probabilities must have the same length")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities must be finite")
    if (probabilities < 0).any():
        raise ValueError("probabilities must be non-negative")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("each probability row must sum to one")
    return labels.astype(int), probabilities


def per_sample_log_loss(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    eps: float = 1e-15,
) -> np.ndarray:
    """Return the multi-class log loss for each sample."""

    labels, probabilities = _validate_inputs(labels, probabilities)
    row_index = np.arange(len(labels))
    true_probabilities = probabilities[row_index, labels]
    return -np.log(np.clip(true_probabilities, eps, 1.0))


def multiclass_log_loss(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    eps: float = 1e-15,
) -> float:
    """Return mean multi-class log loss."""

    return float(per_sample_log_loss(labels, probabilities, eps=eps).mean())


def multiclass_accuracy(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Return argmax accuracy for a three-class probability matrix."""

    labels, probabilities = _validate_inputs(labels, probabilities)
    return float((probabilities.argmax(axis=1) == labels).mean())


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    n_boot: int = 2_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return a percentile bootstrap interval for the sample mean."""

    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("values must be a non-empty one-dimensional array")
    if not np.isfinite(values).all():
        raise ValueError("values must be finite")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample = rng.choice(values, size=len(values), replace=True)
        boot_means[index] = sample.mean()

    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return float(lower), float(upper), float(values.mean())


def bootstrap_group_mean_ci(
    values: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 2_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return a cluster-bootstrap interval for a row-weighted mean.

    Groups are resampled with replacement, and every row belonging to a selected
    group is included. This accounts for multiple comparisons sharing a prompt.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    boot_means, mean = bootstrap_group_means(values, groups, n_boot=n_boot, seed=seed)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return float(lower), float(upper), mean


def bootstrap_group_means(
    values: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 2_000,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Return aggregate group-bootstrap draws and the observed row-weighted mean."""

    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups, dtype=object)
    if values.ndim != 1 or groups.ndim != 1:
        raise ValueError("values and groups must be one-dimensional")
    if len(values) == 0 or len(values) != len(groups):
        raise ValueError("values and groups must be non-empty and aligned")
    if not np.isfinite(values).all():
        raise ValueError("values must be finite")
    if any(group is None for group in groups):
        raise ValueError("groups must not contain missing values")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")

    _, inverse = np.unique(groups, return_inverse=True)
    group_sums = np.bincount(inverse, weights=values)
    group_counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sampled_groups = rng.integers(0, len(group_counts), size=len(group_counts))
        boot_means[index] = (
            group_sums[sampled_groups].sum()
            / group_counts[sampled_groups].sum()
        )

    return boot_means, float(values.mean())
