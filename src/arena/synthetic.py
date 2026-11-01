"""Controlled synthetic data for validating the S2BT probability model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arena.s2bt import compose_s2bt


@dataclass(frozen=True)
class SyntheticArenaData:
    """Synthetic response embeddings and three-class preference labels."""

    z_a: np.ndarray
    z_b: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    true_probabilities: np.ndarray


def generate_synthetic_arena_data(
    *,
    n_groups: int = 3_000,
    responses_per_group: int = 2,
    feature_dim: int = 4,
    noise: float = 0.65,
    seed: int = 42,
) -> SyntheticArenaData:
    """Generate data with a known tie and Bradley-Terry winner mechanism.

    The observed per-side embeddings are noisy measurements of latent response
    qualities. Labels are sampled from a known three-class distribution, which
    provides an irreducible log-loss floor and a controlled test of whether a
    model captures symmetry and tie structure.
    """

    if n_groups < 1 or responses_per_group < 1:
        raise ValueError("n_groups and responses_per_group must be positive")
    if feature_dim < 1:
        raise ValueError("feature_dim must be positive")
    if noise < 0:
        raise ValueError("noise must be non-negative")

    rng = np.random.default_rng(seed)
    n_samples = n_groups * responses_per_group
    groups = np.repeat(np.arange(n_groups), responses_per_group)

    latent_a = rng.normal(size=(n_samples, feature_dim))
    latent_b = rng.normal(size=(n_samples, feature_dim))
    z_a = latent_a + noise * rng.normal(size=latent_a.shape)
    z_b = latent_b + noise * rng.normal(size=latent_b.shape)

    # The mean quality difference is a lower-variance, interpretable signal.
    quality_difference = 1.8 * (latent_a - latent_b).mean(axis=1)
    tie_probability = 1.0 / (
        1.0 + np.exp(0.65 + 2.1 * np.abs(quality_difference))
    )
    a_win_given_non_tie = 1.0 / (1.0 + np.exp(-1.8 * quality_difference))
    true_probabilities = compose_s2bt(
        tie_probability,
        a_win_given_non_tie,
    )

    uniforms = rng.random(n_samples)
    cumulative = np.cumsum(true_probabilities, axis=1)
    labels = (uniforms[:, None] > cumulative).sum(axis=1)

    return SyntheticArenaData(
        z_a=z_a,
        z_b=z_b,
        labels=labels.astype(int),
        groups=groups,
        true_probabilities=true_probabilities,
    )
