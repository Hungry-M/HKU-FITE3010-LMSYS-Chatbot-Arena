from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from arena.baseline import make_prior_submission
from arena.submission import validate_submission


def train_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "winner_model_a": [1, 1, 0, 0],
            "winner_model_b": [0, 0, 1, 0],
            "winner_tie": [0, 0, 0, 1],
        }
    )


def test_prior_submission_matches_test_ids_and_schema() -> None:
    frame = make_prior_submission(train_frame(), pd.DataFrame({"id": [10, 11]}))

    validate_submission(frame, [10, 11])
    assert frame["id"].tolist() == [10, 11]
    assert np.allclose(frame["winner_model_a"], 0.5)
    assert np.allclose(frame["winner_model_b"], 0.25)
    assert np.allclose(frame["winner_tie"], 0.25)


def test_prior_submission_rejects_missing_labels() -> None:
    train = train_frame().drop(columns="winner_tie")
    with pytest.raises(ValueError, match="missing label columns"):
        make_prior_submission(train, pd.DataFrame({"id": [10]}))
