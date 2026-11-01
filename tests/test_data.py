from __future__ import annotations

import pandas as pd
import pytest

from arena.data import canonicalize_prompt, labels_from_one_hot


def test_labels_follow_a_b_tie_order() -> None:
    frame = pd.DataFrame(
        {
            "winner_model_a": [1, 0, 0],
            "winner_model_b": [0, 1, 0],
            "winner_tie": [0, 0, 1],
        }
    )
    assert labels_from_one_hot(frame).tolist() == [0, 1, 2]


def test_labels_reject_rows_with_multiple_winners() -> None:
    frame = pd.DataFrame(
        {
            "winner_model_a": [1],
            "winner_model_b": [1],
            "winner_tie": [0],
        }
    )
    with pytest.raises(ValueError, match="Exactly one label"):
        labels_from_one_hot(frame)


def test_prompt_canonicalization_handles_json_lists() -> None:
    first = '["Write   a poem"]'
    second = "write a POEM"
    assert canonicalize_prompt(first) == canonicalize_prompt(second)
