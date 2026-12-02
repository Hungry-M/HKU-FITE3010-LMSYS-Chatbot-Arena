"""A/B-symmetric calibration for a frozen three-outcome judge."""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit, softmax


def _histogram(x, positive, boundaries, prior_count=20):
    bins = np.searchsorted(boundaries, x, side="right")
    counts = np.bincount(bins, minlength=len(boundaries) + 1)
    positives = np.bincount(bins, weights=positive, minlength=len(counts))
    global_rate = (positive.sum() + 1) / (len(positive) + 2)
    rates = (positives + prior_count * global_rate) / (counts + prior_count)
    return {"boundaries": boundaries, "counts": counts.tolist(),
            "positive": positives.tolist(), "rates": rates.tolist()}


def _lookup(x, table):
    indices = np.searchsorted(table["boundaries"], x, side="right")
    return np.asarray(table["rates"])[indices]


def fit_histogram(probabilities, labels):
    """Fit on valid, already-floored predictions and held-out-group labels."""
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels)
    if y.ndim != 1 or p.shape != (len(y), 3) or not len(y) or not np.isin(y, [0, 1, 2]).all():
        raise ValueError("Expected matched A/B/tie probabilities and labels")
    if not np.isfinite(p).all() or (p <= 0).any() or not np.allclose(p.sum(axis=1), 1.0):
        raise ValueError("Expected finite, positive and normalized probabilities")
    unequal_non_tie = (y != 2) & (p[:, 0] != p[:, 1])
    selected_winner = p[:, :2].argmax(axis=1)
    win_confidence = p[:, :2].max(axis=1) / (1 - p[:, 2])
    return {
        "tie": _histogram(p[:, 2], y == 2, [0.10, 0.30, 0.60]),
        "winner_given_no_tie": _histogram(win_confidence[unequal_non_tie],
                                         selected_winner[unequal_non_tie] == y[unequal_non_tie], [0.60, 0.80]),
    }


def apply_histogram(probabilities, table):
    """Apply the frozen lookup to positive A/B/tie probabilities."""
    p = np.asarray(probabilities, dtype=float)
    tie = _lookup(p[:, 2], table["tie"])
    cond_top = _lookup(p[:, :2].max(axis=1) / (1 - p[:, 2]), table["winner_given_no_tie"])
    cond_a = np.where(p[:, 0] >= p[:, 1], cond_top, 1 - cond_top)
    cond_a[p[:, 0] == p[:, 1]] = 0.5
    return np.column_stack([(1 - tie) * cond_a, (1 - tie) * (1 - cond_a), tie])


def apply_tie_only(probabilities, valid, calibration):
    """Calibrate raw A/B/tie vectors with the frozen standalone V1 settings.

    Each entry in ``valid`` is the upstream format check for the corresponding
    row. Invalid predictions use three equal probabilities.
    """
    probabilities = np.asarray(probabilities, dtype=float)
    valid = np.asarray(valid)
    if probabilities.shape != (valid.size, 3) or valid.ndim != 1 or valid.dtype != bool:
        raise ValueError("Expected A/B/tie rows and a matching boolean validity mask")
    raw = probabilities[valid]
    if not np.isfinite(raw).all() or (raw < 0).any() or not np.allclose(raw.sum(axis=1), 1.0):
        raise ValueError("Expected finite, normalized probabilities on valid rows")

    tie_config = calibration["standalone_tie_calibration"]
    floor = tie_config["probability_floor"]
    floored = (1 - 3 * floor) * raw + floor
    tie = expit(tie_config["slope"] * logit(floored[:, 2]) + tie_config["intercept"])
    conditional_ab = softmax(calibration["inverse_temperature"] * np.log(floored[:, :2]), axis=1)
    result = np.full(probabilities.shape, 1 / 3)
    result[valid, :2] = conditional_ab * (1 - tie[:, None])
    result[valid, 2] = tie
    return result
