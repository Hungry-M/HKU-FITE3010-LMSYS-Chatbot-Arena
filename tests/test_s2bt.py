from __future__ import annotations

import numpy as np
import pytest

from arena.s2bt import S2BTClassifier, compose_s2bt
from arena.synthetic import generate_synthetic_arena_data


def test_composition_sums_to_one_and_swaps_exactly() -> None:
    p_tie = np.array([0.1, 0.5, 0.9])
    p_a_non_tie = np.array([0.2, 0.5, 0.7])

    probabilities = compose_s2bt(p_tie, p_a_non_tie)
    swapped = compose_s2bt(p_tie, 1.0 - p_a_non_tie)

    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert np.allclose(swapped, probabilities[:, [1, 0, 2]])


def test_classifier_is_exchange_consistent_after_fitting() -> None:
    data = generate_synthetic_arena_data(
        n_groups=120,
        responses_per_group=2,
        seed=7,
    )
    model = S2BTClassifier(random_state=7).fit(
        data.z_a,
        data.z_b,
        data.labels,
    )

    original = model.predict_proba(data.z_a, data.z_b)
    swapped = model.predict_proba(data.z_b, data.z_a)

    assert np.allclose(original.sum(axis=1), 1.0)
    assert np.allclose(swapped, original[:, [1, 0, 2]], atol=1e-12)


def test_composition_rejects_invalid_probabilities() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compose_s2bt(np.array([1.1]), np.array([0.5]))
