from __future__ import annotations

import numpy as np
import pytest

from arena.metrics import bootstrap_group_mean_ci, multiclass_log_loss


def test_perfect_predictions_have_zero_log_loss() -> None:
    labels = np.array([0, 1, 2])
    probabilities = np.eye(3)
    assert multiclass_log_loss(labels, probabilities) == pytest.approx(0.0)


def test_uniform_predictions_match_closed_form() -> None:
    labels = np.array([0, 1, 2])
    probabilities = np.full((3, 3), 1.0 / 3.0)
    assert multiclass_log_loss(labels, probabilities) == pytest.approx(
        np.log(3.0)
    )


def test_rejects_probability_rows_that_do_not_sum_to_one() -> None:
    with pytest.raises(ValueError, match="sum to one"):
        multiclass_log_loss(
            np.array([0]),
            np.array([[0.2, 0.2, 0.2]]),
        )


def test_group_bootstrap_returns_interval_around_mean() -> None:
    values = np.array([0.1, 0.1, 0.4, 0.4, 0.8, 0.8])
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    lower, upper, mean = bootstrap_group_mean_ci(
        values,
        groups,
        n_boot=200,
        seed=3,
    )

    assert mean == pytest.approx(0.4333333333)
    assert lower <= mean <= upper
