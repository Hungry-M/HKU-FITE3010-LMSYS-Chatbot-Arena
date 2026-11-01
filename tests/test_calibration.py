from __future__ import annotations

import numpy as np

from arena.calibration import apply_temperature


def test_temperature_scaling_preserves_rows_and_argmax() -> None:
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.2, 0.7],
        ]
    )
    scaled = apply_temperature(probabilities, 2.5)

    assert np.allclose(scaled.sum(axis=1), 1.0)
    assert np.array_equal(scaled.argmax(axis=1), probabilities.argmax(axis=1))


def test_higher_temperature_reduces_confidence() -> None:
    probabilities = np.array([[0.9, 0.05, 0.05]])
    cooler = apply_temperature(probabilities, 1.0)
    warmer = apply_temperature(probabilities, 3.0)

    assert warmer.max() < cooler.max()
