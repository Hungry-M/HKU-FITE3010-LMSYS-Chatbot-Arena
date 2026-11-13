"""Extract independent pair features in ordered row batches."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pandas as pd

from arena.data import PROMPT_COLUMNS
from arena.text_features import pair_features


def _feature_batch(frame: pd.DataFrame) -> pd.DataFrame:
    features, _ = pair_features(*(frame[name] for name in PROMPT_COLUMNS))
    return features


def extract_pair_features(frame: pd.DataFrame, *, workers: int = 1) -> pd.DataFrame:
    """Return the same features and row order as serial extraction."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1 or len(frame) <= 1_024:
        return _feature_batch(frame)

    text = frame.loc[:, list(PROMPT_COLUMNS)]
    batches = (text.iloc[start:start + 1_024] for start in range(0, len(text), 1_024))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as executor:
        return pd.concat(executor.map(_feature_batch, batches), ignore_index=True)
