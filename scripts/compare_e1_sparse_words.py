"""Prepare fold-local word unigram and bigram counts for the sparse branch."""

from dataclasses import dataclass
from itertools import chain

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer

from arena.data import PROMPT_COLUMNS
from arena.field_tfidf import WORD_OPTIONS
from arena.text_features import decode_text
from scripts.compare_e1_char_svd import BATCH_ROWS, VOCAB_ROWS
from scripts.low_memory_e1_projection import DiskCountField


@dataclass(frozen=True)
class CharacterAndWordCounts:
    characters: DiskCountField
    words: DiskCountField

    @property
    def shape(self):
        return self.characters.shape[0], self.characters.shape[1] + self.words.shape[1]

    def read_rows(self, rows):
        return hstack((self.characters.read_rows(rows), self.words.read_rows(rows)), format="csr")


def fit_word_counter(frame, official, *, seed):
    sampled = np.random.default_rng(seed).choice(official, size=min(VOCAB_ROWS, len(official)), replace=False)
    rows = frame.iloc[np.sort(sampled)]
    documents = chain.from_iterable(map(decode_text, rows[field]) for field in PROMPT_COLUMNS)
    options = {name: WORD_OPTIONS[name] for name in ("ngram_range", "max_features", "min_df", "max_df")}
    return CountVectorizer(**options, dtype=np.float32).fit(documents)


def store_word_counts(frame, needed, scratch, *, counter):
    fields = []
    for name in PROMPT_COLUMNS:
        values = scratch / f"words-{name}.values"
        indices = scratch / f"words-{name}.indices"
        sizes = np.zeros(len(frame) + 1, dtype=np.int64)
        with values.open("xb") as data_file, indices.open("xb") as index_file:
            for start in range(0, len(needed), BATCH_ROWS):
                block_rows = needed[start:start + BATCH_ROWS]
                block = counter.transform(map(decode_text, frame[name].iloc[block_rows]))
                block.data.tofile(data_file)
                block.indices.tofile(index_file)
                sizes[block_rows + 1] = np.diff(block.indptr)
        np.cumsum(sizes, out=sizes)
        fields.append(DiskCountField(values, indices, sizes, (len(frame), len(counter.vocabulary_))))
    return tuple(fields)
