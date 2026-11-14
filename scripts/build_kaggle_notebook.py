"""Build a self-contained, offline Kaggle submission notebook from repo sources.

This script reads only tracked Python source files. It never loads competition
data, predictions, credentials, or model artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "submit_lgbm_baseline.ipynb"
M4_CONFIG_PATH = ROOT / "configs" / "ml_v1_m4.json"
EMBEDDED_SOURCES = (
    ("data", ROOT / "src" / "arena" / "data.py"),
    ("text_features", ROOT / "src" / "arena" / "text_features.py"),
    ("submission", ROOT / "src" / "arena" / "submission.py"),
)

MODEL_SOURCE = '''import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier


def make_model() -> LGBMClassifier:
    return LGBMClassifier(**FROZEN_MODEL_PARAMS)


def make_submission(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    model_factory=make_model,
) -> pd.DataFrame:
    """Fit on labelled training rows and predict every supplied test row."""
    required_test = {"id", "prompt", "response_a", "response_b"}
    missing_test = required_test.difference(test.columns)
    if missing_test:
        raise ValueError(f"Test data is missing columns: {sorted(missing_test)}")
    if test["id"].isna().any() or test["id"].duplicated().any():
        raise ValueError("Test IDs must be present and unique")

    labels = labels_from_one_hot(train)
    train_features, feature_names = pair_features(
        train["prompt"], train["response_a"], train["response_b"]
    )
    test_features, test_feature_names = pair_features(
        test["prompt"], test["response_a"], test["response_b"]
    )
    if test_feature_names != feature_names:
        raise ValueError("Train and test feature schemas do not match")

    model = model_factory()
    model.fit(train_features, labels)
    probabilities = np.asarray(model.predict_proba(test_features), dtype=float)
    if probabilities.shape != (len(test), len(model.classes_)):
        raise ValueError("Model probability shape does not match test rows")
    ordered = np.zeros((len(test), 3), dtype=float)
    ordered[:, np.asarray(model.classes_, dtype=int)] = probabilities
    result = pd.DataFrame(ordered, columns=PROBABILITY_COLUMNS)
    result.insert(0, "id", test["id"].to_numpy())
    validate_submission(result, test["id"])
    return result
'''

RUN_SOURCE = '''import os
from pathlib import Path

# The visible three-row test is only an example in this Code Competition.
# Kaggle replaces it during scoring; predict every row without fixed IDs.
configured_input = os.environ.get("LMSYS_INPUT_DIR")
if configured_input:
    data_dir = Path(configured_input)
else:
    competition_dirs = (
        Path("/kaggle/input/competitions/lmsys-chatbot-arena"),
        Path("/kaggle/input/lmsys-chatbot-arena"),
    )
    data_dir = next((p for p in competition_dirs if (p / "train.csv").is_file() and (p / "test.csv").is_file()), None)
    if data_dir is None:
        raise FileNotFoundError("Attach the LMSYS competition dataset in Kaggle Notebook inputs")
train = pd.read_csv(data_dir / "train.csv")
test = pd.read_csv(data_dir / "test.csv")
submission = make_submission(train, test)
working_dir = Path(os.environ.get("LMSYS_WORKING_DIR", "/kaggle/working"))
output_path = working_dir / "submission.csv"
submission.to_csv(output_path, index=False)
print(f"Prepared {len(submission):,} prediction rows.")
'''


def _code_cell(source: str, tag: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "id": tag,
        "execution_count": None,
        "metadata": {"tags": [tag]},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def build_notebook() -> dict[str, object]:
    freeze = json.loads(M4_CONFIG_PATH.read_bytes())
    params = {**freeze["model"], "n_jobs": freeze["runtime"]["notebook_model_threads"]}
    model_source = f"FROZEN_MODEL_PARAMS = {params!r}\n\n" + MODEL_SOURCE
    cells: list[dict[str, object]] = [
        {
            "cell_type": "markdown",
            "id": "overview",
            "metadata": {},
            "source": [
                "# LMSYS E1 LightGBM submission\n",
                "\n",
                "Offline Code Competition notebook. It trains the uncalibrated ",
                "80-feature LightGBM model frozen for M4 on the supplied training set ",
                "and predicts every test row. Source cells are generated from this ",
                "repository by `scripts/build_kaggle_notebook.py`; do not edit ",
                "the embedded copies by hand. No credentials or internet access ",
                "are required.\n",
            ],
        }
    ]
    for tag, source_path in EMBEDDED_SOURCES:
        cells.append(_code_cell(source_path.read_text(encoding="utf-8"), tag))
    cells.append(_code_cell(model_source, "model"))
    cells.append(_code_cell(RUN_SOURCE, "run"))
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(
        json.dumps(build_notebook(), ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
