from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from arena.submission import validate_submission


def valid_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2],
            "winner_model_a": [0.2, 0.1],
            "winner_model_b": [0.3, 0.7],
            "winner_tie": [0.5, 0.2],
        }
    )


def test_accepts_valid_probabilities() -> None:
    frame = valid_frame()
    validate_submission(frame, [1, 2])


def test_rejects_missing_column() -> None:
    frame = valid_frame().drop(columns="winner_tie")
    with pytest.raises(ValueError, match="Missing submission columns"):
        validate_submission(frame)


def test_rejects_rows_that_do_not_sum_to_one() -> None:
    frame = valid_frame()
    frame.loc[0, "winner_tie"] = 0.4
    with pytest.raises(ValueError, match="must sum to one"):
        validate_submission(frame)


def test_rejects_duplicate_ids() -> None:
    frame = valid_frame()
    frame.loc[1, "id"] = 1
    with pytest.raises(ValueError, match="duplicate ids"):
        validate_submission(frame)


def test_rejects_non_finite_probabilities() -> None:
    frame = valid_frame()
    frame.loc[0, "winner_tie"] = np.inf
    with pytest.raises(ValueError, match="finite"):
        validate_submission(frame)


def test_rejects_ids_that_do_not_match_sample() -> None:
    frame = valid_frame()
    with pytest.raises(ValueError, match="IDs do not match"):
        validate_submission(frame, [1, 3])
