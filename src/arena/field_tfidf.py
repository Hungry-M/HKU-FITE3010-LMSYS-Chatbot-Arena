"""Word TF-IDF with a shared vocabulary and separate prompt/A/B columns."""

from __future__ import annotations

from itertools import chain

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from arena.data import PROMPT_COLUMNS
from arena.text_features import decode_text

WORD_OPTIONS = {
    "ngram_range": (1, 2),
    "max_features": 30_000,
    "min_df": 3,
    "max_df": 0.95,
    "sublinear_tf": True,
    "norm": "l2",
}


class FieldTfidf:
    """Fit one vocabulary and IDF across fields from the same training rows."""

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(dtype=np.float32, **WORD_OPTIONS)

    def fit_transform(self, train: pd.DataFrame) -> csr_matrix:
        fields = self._decode_fields(train)
        encoded = self.vectorizer.fit_transform(chain.from_iterable(fields))
        encoded.sort_indices()
        rows = len(train)
        blocks = [encoded[i * rows:(i + 1) * rows] for i in range(len(fields))]
        return hstack(blocks, format="csr", dtype=np.float32)

    def transform(self, frame: pd.DataFrame) -> csr_matrix:
        return self._transform_fields(self._decode_fields(frame))

    @staticmethod
    def _decode_fields(frame: pd.DataFrame) -> list[list[str]]:
        return [[decode_text(value) for value in frame[name]] for name in PROMPT_COLUMNS]

    def _transform_fields(self, fields: list[list[str]]) -> csr_matrix:
        blocks = [self.vectorizer.transform(field) for field in fields]
        return hstack(blocks, format="csr", dtype=np.float32)
