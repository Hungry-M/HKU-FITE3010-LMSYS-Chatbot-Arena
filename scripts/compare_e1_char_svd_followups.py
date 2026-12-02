"""Train a last-turn matching or two-head candidate on the fixed E1 split."""

from __future__ import annotations

import json
from itertools import chain

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from arena.data import PROMPT_COLUMNS
from arena.field_tfidf import WORD_OPTIONS
from scripts.compare_e1_char_svd_swap import predict_swap_average
from scripts.train_lgbm_baseline import build_lgbm_classifier

MATCH_COLUMNS = ("a_last_turn_tfidf", "b_last_turn_tfidf", "diff_last_turn_tfidf")


def text_turns(value):
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return [value]
        if isinstance(parsed, list):
            return [item if isinstance(item, str) else "" for item in parsed]
        return [parsed] if isinstance(parsed, str) else [value]
    return []


def last_turn_texts(frame):
    prompts, a_values, b_values, multi = [], [], [], []
    for row in frame[list(PROMPT_COLUMNS)].itertuples(index=False, name=None):
        prompt, a, b = map(text_turns, row)
        turn = len(prompt) - 1
        prompts.append(prompt[turn] if turn >= 0 else "")
        a_values.append(a[turn] if 0 <= turn < len(a) else "")
        b_values.append(b[turn] if 0 <= turn < len(b) else "")
        multi.append(turn > 0 and bool(prompts[-1].strip())
                     and bool(a_values[-1].strip() or b_values[-1].strip()))
    return (prompts, a_values, b_values), np.asarray(multi, dtype=bool)


def last_turn_matching(frame, train_rows, validation_rows):
    fit_texts, _ = last_turn_texts(frame.iloc[train_rows])
    validation_texts, multi = last_turn_texts(frame.iloc[validation_rows])
    vectorizer = TfidfVectorizer(dtype=np.float32, **WORD_OPTIONS)
    vectorizer.fit(chain.from_iterable(fit_texts))

    def transform(texts):
        prompts, side_a, side_b = texts
        output = np.empty((len(prompts), 3), dtype=np.float32)
        for start in range(0, len(prompts), 1024):
            end = start + 1024
            query = vectorizer.transform(prompts[start:end])
            for column, side in enumerate((side_a, side_b)):
                answer = vectorizer.transform(side[start:end])
                output[start:end, column] = np.asarray(query.multiply(answer).sum(axis=1)).ravel()
        output[:, 2] = output[:, 0] - output[:, 1]
        return output

    return transform(fit_texts), transform(validation_texts), multi


class TwoStageModel:
    def __init__(self, seed):
        params = build_lgbm_classifier(trees=500, seed=seed).get_params()
        params.pop("num_class")
        params["objective"] = "binary"
        self.tie = LGBMClassifier(**params)
        self.winner = LGBMClassifier(**params)

    def fit(self, design, labels, weights):
        tied = labels == 2
        self.tie.fit(design, tied, sample_weight=weights)
        self.winner.fit(design.loc[~tied], labels[~tied] == 0, sample_weight=weights[~tied])
        if not all(np.array_equal(head.classes_, [False, True]) for head in (self.tie, self.winner)):
            raise ValueError("unexpected binary probability order")

    def predict_proba(self, design):
        tie = self.tie.predict_proba(design)[:, 1]
        a_given_decisive = self.winner.predict_proba(design)[:, 1]
        return np.column_stack([(1.0 - tie) * a_given_decisive, (1.0 - tie) * (1.0 - a_given_decisive), tie])


def predict_followup(method, frame, train_rows, validation_rows, features, train_char, validation_char,
                     labels, weights, *, seed):
    train_numeric, validation_numeric = features.iloc[train_rows], features.iloc[validation_rows]
    train_y = labels[train_rows]
    metadata = {}
    if method == "last_turn_matching":
        added_train, added_validation, multi = last_turn_matching(frame, train_rows, validation_rows)
        numerical_columns = [*features.columns, *MATCH_COLUMNS]
        train_numeric = pd.DataFrame(np.hstack([train_numeric, added_train]), columns=numerical_columns)
        validation_numeric = pd.DataFrame(np.hstack([validation_numeric, added_validation]), columns=numerical_columns)
        metadata = {"multi_turn_validation_rows": int(multi.sum()), "added_features": list(MATCH_COLUMNS)}
    columns = [*train_numeric.columns, *(f"char_svd_{i}" for i in range(train_char.shape[1]))]
    design = pd.DataFrame(np.hstack([train_numeric, train_char]), columns=columns)
    if method == "last_turn_matching":
        model = build_lgbm_classifier(trees=500, seed=seed)
        model.fit(design, train_y, sample_weight=weights)
        if not np.array_equal(model.classes_, [0, 1, 2]):
            raise ValueError("unexpected multiclass probability order")
        fits = 1
    elif method == "two_stage":
        model = TwoStageModel(seed)
        model.fit(design, train_y, weights)
        metadata = {"tie_fit_rows": len(train_y), "winner_fit_rows": int((train_y != 2).sum())}
        fits = 2
    else:
        raise ValueError(f"unrecognized follow-up: {method}")
    probabilities = predict_swap_average(model, validation_numeric, np.hsplit(validation_char, 3), columns)
    return probabilities, fits, {**metadata, "feature_count": len(columns)}
