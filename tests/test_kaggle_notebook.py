"""Synthetic checks for the offline Kaggle notebook; no competition data."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from scripts.build_kaggle_notebook import NOTEBOOK_PATH, build_notebook


def test_notebook_is_generated_from_current_repository_sources() -> None:
    assert json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8")) == build_notebook()


def test_notebook_predicts_every_supplied_test_row_in_class_order() -> None:
    namespace: dict[str, object] = {}
    for cell in build_notebook()["cells"]:
        if cell["cell_type"] == "code" and cell["metadata"]["tags"] != ["run"]:
            exec("".join(cell["source"]), namespace)

    class FakeModel:
        classes_ = np.array([2, 0, 1])

        def fit(self, features: pd.DataFrame, labels: np.ndarray) -> "FakeModel":
            assert features.shape[1] == 80
            assert set(labels) == {0, 1, 2}
            return self

        def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
            return np.tile([0.2, 0.5, 0.3], (len(features), 1))

    train = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "prompt": ['["Explain"]'] * 3,
            "response_a": ['["First answer"]'] * 3,
            "response_b": ['["Second answer"]'] * 3,
            "winner_model_a": [1, 0, 0],
            "winner_model_b": [0, 1, 0],
            "winner_tie": [0, 0, 1],
        }
    )
    test = pd.DataFrame(
        {
            "id": [10, 11, 12, 13],
            "prompt": ['["Prompt"]'] * 4,
            "response_a": ['["A"]'] * 4,
            "response_b": ['["B"]'] * 4,
        }
    )
    result = namespace["make_submission"](
        train, test, model_factory=FakeModel
    )

    assert result["id"].tolist() == [10, 11, 12, 13]
    assert result[["winner_model_a", "winner_model_b", "winner_tie"]].to_numpy().shape == (4, 3)
    assert np.allclose(
        result[["winner_model_a", "winner_model_b", "winner_tie"]].to_numpy(),
        [0.5, 0.3, 0.2],
    )
