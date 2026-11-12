"""Post-hoc probability calibration and prior blending."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from arena.metrics import multiclass_log_loss


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    """Apply scalar temperature scaling to a probability matrix."""

    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != 3:
        raise ValueError("probabilities must have shape (n_samples, 3)")
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError("temperature must be positive and finite")
    logits = np.log(np.clip(probabilities, 1e-12, 1.0))
    scaled = softmax(logits / temperature, axis=1)
    return scaled / scaled.sum(axis=1, keepdims=True)


def fit_temperature(
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Fit one temperature by minimizing calibration-set log loss."""

    def objective(log_temperature: float) -> float:
        return multiclass_log_loss(
            labels,
            apply_temperature(probabilities, float(np.exp(log_temperature))),
        )

    result = minimize_scalar(
        objective,
        bounds=(-2.0, 3.0),
        method="bounded",
    )
    if not result.success:
        raise RuntimeError(f"Temperature fitting failed: {result.message}")
    return float(np.exp(result.x))


def fit_temperature_and_prior_blend(
    probabilities: np.ndarray,
    labels: np.ndarray,
    prior_probabilities: np.ndarray,
) -> tuple[float, float]:
    """Fit temperature and a mixture weight toward the class prior."""

    prior_probabilities = np.asarray(prior_probabilities, dtype=float)
    if prior_probabilities.shape != (3,):
        raise ValueError("prior_probabilities must have shape (3,)")
    if not np.isclose(prior_probabilities.sum(), 1.0):
        raise ValueError("prior_probabilities must sum to one")

    best_loss = np.inf
    best_temperature = 1.0
    best_weight = 0.0
    for temperature in np.geomspace(0.3, 20.0, 31):
        scaled = apply_temperature(probabilities, float(temperature))
        for weight in np.linspace(0.0, 0.9, 19):
            blended = (1.0 - weight) * scaled + weight * prior_probabilities
            loss = multiclass_log_loss(labels, blended)
            if loss < best_loss:
                best_loss = loss
                best_temperature = float(temperature)
                best_weight = float(weight)
    return best_temperature, best_weight


def apply_temperature_and_prior_blend(
    probabilities: np.ndarray,
    temperature: float,
    prior_weight: float,
    prior_probabilities: np.ndarray,
) -> np.ndarray:
    """Apply a fitted temperature and prior mixture."""

    if not 0 <= prior_weight <= 1:
        raise ValueError("prior_weight must be in [0, 1]")
    scaled = apply_temperature(probabilities, temperature)
    blended = (1.0 - prior_weight) * scaled + prior_weight * prior_probabilities
    return blended / blended.sum(axis=1, keepdims=True)


def cross_fit_calibration(
    probabilities: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Calibrate saved OOF predictions for exploratory comparisons.

    This is not an independent outer-fold evaluation: predictions from the
    other OOF folds may come from base models trained on the evaluated fold.
    Use nested model fitting for an unbiased calibration comparison.
    """

    probabilities = np.asarray(probabilities, dtype=float)
    labels = np.asarray(labels, dtype=int)
    folds = np.asarray(folds, dtype=int)
    if len(probabilities) != len(labels) or len(labels) != len(folds):
        raise ValueError("probabilities, labels, and folds must be aligned")

    calibrated = np.zeros_like(probabilities)
    parameters: list[dict[str, float]] = []
    for fold_index in np.unique(folds):
        fit_mask = folds != fold_index
        validation_mask = ~fit_mask
        counts = np.bincount(labels[fit_mask], minlength=3)
        prior = counts / counts.sum()
        temperature, prior_weight = fit_temperature_and_prior_blend(
            probabilities[fit_mask],
            labels[fit_mask],
            prior,
        )
        calibrated[validation_mask] = apply_temperature_and_prior_blend(
            probabilities[validation_mask],
            temperature,
            prior_weight,
            prior,
        )
        parameters.append(
            {
                "fold": float(fold_index),
                "temperature": temperature,
                "prior_weight": prior_weight,
            }
        )
    return calibrated, parameters
