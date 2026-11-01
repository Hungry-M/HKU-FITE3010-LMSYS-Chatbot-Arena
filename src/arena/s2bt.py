"""Symmetric two-stage Bradley-Terry preference model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROBABILITY_ORDER = ("a_win", "b_win", "tie")


def compose_s2bt(
    tie_probability: np.ndarray,
    a_win_given_non_tie: np.ndarray,
) -> np.ndarray:
    """Compose stage probabilities into A-win, B-win, and tie probabilities."""

    tie_probability = np.asarray(tie_probability, dtype=float)
    a_win_given_non_tie = np.asarray(a_win_given_non_tie, dtype=float)
    if tie_probability.ndim != 1 or a_win_given_non_tie.ndim != 1:
        raise ValueError("stage probabilities must be one-dimensional")
    if len(tie_probability) != len(a_win_given_non_tie):
        raise ValueError("stage probabilities must have the same length")
    if not np.isfinite(tie_probability).all():
        raise ValueError("tie probabilities must be finite")
    if not np.isfinite(a_win_given_non_tie).all():
        raise ValueError("winner probabilities must be finite")
    if ((tie_probability < 0) | (tie_probability > 1)).any():
        raise ValueError("tie probabilities must be in [0, 1]")
    if ((a_win_given_non_tie < 0) | (a_win_given_non_tie > 1)).any():
        raise ValueError("winner probabilities must be in [0, 1]")

    p_tie = np.clip(tie_probability, 1e-12, 1.0 - 1e-12)
    p_a_non_tie = np.clip(a_win_given_non_tie, 1e-12, 1.0 - 1e-12)
    probabilities = np.column_stack(
        (
            (1.0 - p_tie) * p_a_non_tie,
            (1.0 - p_tie) * (1.0 - p_a_non_tie),
            p_tie,
        )
    )
    return probabilities / probabilities.sum(axis=1, keepdims=True)


@dataclass
class S2BTClassifier:
    """Linear prototype with a symmetric tie head and antisymmetric winner head.

    The winner head has no intercept and operates on ``z_a - z_b``. Swapping the
    two responses therefore changes ``p(A wins | not tie)`` to its complement
    exactly, while the tie head receives only symmetric features.
    """

    regularization: float = 1.0
    max_iter: int = 2_000
    random_state: int = 42

    def fit(
        self,
        z_a: np.ndarray,
        z_b: np.ndarray,
        labels: np.ndarray,
    ) -> "S2BTClassifier":
        z_a, z_b, labels = self._validate_inputs(z_a, z_b, labels)

        tie_target = (labels == 2).astype(int)
        if len(np.unique(tie_target)) != 2:
            raise ValueError("training data must contain both ties and non-ties")

        symmetric_features = self._symmetric_features(z_a, z_b)
        self.tie_scaler_ = StandardScaler()
        tie_features = self.tie_scaler_.fit_transform(symmetric_features)
        self.tie_model_ = LogisticRegression(
            C=self.regularization,
            max_iter=self.max_iter,
            random_state=self.random_state,
        ).fit(tie_features, tie_target)

        non_tie_mask = labels != 2
        winner_target = (labels[non_tie_mask] == 0).astype(int)
        if len(np.unique(winner_target)) != 2:
            raise ValueError("non-tie training data must contain A and B wins")

        antisymmetric_features = z_a[non_tie_mask] - z_b[non_tie_mask]
        self.winner_scaler_ = StandardScaler(with_mean=False)
        winner_features = self.winner_scaler_.fit_transform(antisymmetric_features)
        self.winner_model_ = LogisticRegression(
            C=self.regularization,
            fit_intercept=False,
            max_iter=self.max_iter,
            random_state=self.random_state,
        ).fit(winner_features, winner_target)
        return self

    def predict_components(
        self,
        z_a: np.ndarray,
        z_b: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._check_fitted()
        z_a, z_b, _ = self._validate_inputs(z_a, z_b, None)

        symmetric_features = self._symmetric_features(z_a, z_b)
        tie_features = self.tie_scaler_.transform(symmetric_features)
        p_tie = self.tie_model_.predict_proba(tie_features)[:, 1]

        antisymmetric_features = z_a - z_b
        winner_features = self.winner_scaler_.transform(antisymmetric_features)
        p_a_given_non_tie = self.winner_model_.predict_proba(winner_features)[:, 1]
        return p_tie, p_a_given_non_tie

    def predict_proba(self, z_a: np.ndarray, z_b: np.ndarray) -> np.ndarray:
        p_tie, p_a_given_non_tie = self.predict_components(z_a, z_b)
        return compose_s2bt(p_tie, p_a_given_non_tie)

    @staticmethod
    def _symmetric_features(z_a: np.ndarray, z_b: np.ndarray) -> np.ndarray:
        return np.hstack((z_a + z_b, np.abs(z_a - z_b)))

    @staticmethod
    def _validate_inputs(
        z_a: np.ndarray,
        z_b: np.ndarray,
        labels: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        z_a = np.asarray(z_a, dtype=float)
        z_b = np.asarray(z_b, dtype=float)
        if z_a.ndim != 2 or z_b.ndim != 2:
            raise ValueError("response embeddings must be two-dimensional")
        if z_a.shape != z_b.shape:
            raise ValueError("response embeddings must have the same shape")
        if len(z_a) == 0:
            raise ValueError("response embeddings must not be empty")
        if not np.isfinite(z_a).all() or not np.isfinite(z_b).all():
            raise ValueError("response embeddings must be finite")

        if labels is None:
            return z_a, z_b, None
        labels = np.asarray(labels, dtype=int)
        if labels.ndim != 1 or len(labels) != len(z_a):
            raise ValueError("labels must be a one-dimensional matching array")
        if not set(np.unique(labels)).issubset({0, 1, 2}):
            raise ValueError("labels must use 0=A win, 1=B win, and 2=tie")
        return z_a, z_b, labels

    def _check_fitted(self) -> None:
        if not hasattr(self, "tie_model_") or not hasattr(self, "winner_model_"):
            raise RuntimeError("S2BTClassifier must be fitted before prediction")
