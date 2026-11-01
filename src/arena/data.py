"""Competition data loading, validation, and prompt grouping."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ID_COLUMN = "id"
LABEL_COLUMNS = (
    "winner_model_a",
    "winner_model_b",
    "winner_tie",
)
PROMPT_COLUMNS = ("prompt", "response_a", "response_b")


def load_competition_data(
    data_dir: str | Path = "data/raw",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test, and sample submission with basic schema checks."""

    data_dir = Path(data_dir)
    paths = {
        "train": data_dir / "train.csv",
        "test": data_dir / "test.csv",
        "sample_submission": data_dir / "sample_submission.csv",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing competition files: {missing}")

    train = pd.read_csv(paths["train"])
    test = pd.read_csv(paths["test"])
    sample = pd.read_csv(paths["sample_submission"])

    expected_train = {ID_COLUMN, *PROMPT_COLUMNS, *LABEL_COLUMNS}
    missing_train = expected_train.difference(train.columns)
    if missing_train:
        raise ValueError(f"Training data is missing columns: {sorted(missing_train)}")
    if not {ID_COLUMN, *PROMPT_COLUMNS}.issubset(test.columns):
        raise ValueError("Test data is missing required ID or text columns")
    if not {ID_COLUMN, *LABEL_COLUMNS}.issubset(sample.columns):
        raise ValueError("Sample submission is missing required columns")

    for name, frame in (("train", train), ("test", test), ("sample", sample)):
        if frame[ID_COLUMN].isna().any():
            raise ValueError(f"{name} contains missing IDs")
        if frame[ID_COLUMN].duplicated().any():
            raise ValueError(f"{name} contains duplicate IDs")

    if set(test[ID_COLUMN].astype(str)) != set(sample[ID_COLUMN].astype(str)):
        raise ValueError("Test and sample-submission IDs do not match")

    return train, test, sample


def labels_from_one_hot(frame: pd.DataFrame) -> np.ndarray:
    """Convert one-hot labels to 0=A, 1=B, 2=tie with strict validation."""

    missing = [name for name in LABEL_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing label columns: {missing}")
    values = frame.loc[:, LABEL_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any():
        raise ValueError("Labels contain missing or non-numeric values")
    array = values.to_numpy(dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("Labels must be finite")
    if not np.allclose(array.sum(axis=1), 1.0):
        raise ValueError("Exactly one label must be selected for every row")
    if ((array != 0) & (array != 1)).any():
        raise ValueError("Labels must be binary one-hot values")
    return array.argmax(axis=1).astype(np.int64)


def canonicalize_prompt(prompt: str) -> str:
    """Normalize prompt text for duplicate detection and fold grouping."""

    if prompt is None or (isinstance(prompt, float) and np.isnan(prompt)):
        raise ValueError("Prompt must not be missing")
    try:
        parsed = json.loads(prompt)
    except (TypeError, json.JSONDecodeError):
        parsed = prompt

    if isinstance(parsed, list):
        text = " ".join(str(item) for item in parsed)
    else:
        text = str(parsed)
    normalized = " ".join(text.split()).strip().lower()
    if not normalized:
        raise ValueError("Prompt must not be empty")
    return normalized


def prompt_groups(prompts: pd.Series) -> np.ndarray:
    """Return canonical prompt group keys."""

    return np.array(
        [canonicalize_prompt(value) for value in prompts],
        dtype=object,
    )
