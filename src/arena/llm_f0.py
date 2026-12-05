"""Shared F0 rows, text budgets, and probability scoring for LLM notebooks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pandas as pd

from arena.data import ID_COLUMN, LABEL_COLUMNS, PROMPT_COLUMNS
from arena.development import make_development_split
from arena.metrics import multiclass_log_loss

F0_COUNTS = (30_483, 15_439)
F1_COUNTS = (30_577, 15_345)
F0_CSV_SHA256 = "0692154aaf20fc6649090c3f49b6b5dd1e693a765ecb5f0856ae0da5946f5be2"


def load_f0(train_csv: Path, split_config: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use the locked development masks in development-row coordinates."""
    return _load_development_fold(train_csv, split_config, F0_COUNTS)


def load_f1(train_csv: Path, split_config: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the locked F1 fit and validation rows, excluding the final holdout."""
    return _load_development_fold(train_csv, split_config, F1_COUNTS, fold=1)


def _load_development_fold(train_csv, split_config, counts, *, fold=None):
    config = json.loads(split_config.read_text(encoding="utf-8"))
    fold = config["screening_fold"] if fold is None else fold
    frame = pd.read_csv(train_csv, usecols=[ID_COLUMN, *PROMPT_COLUMNS, *LABEL_COLUMNS])
    if frame[ID_COLUMN].isna().any() or frame[ID_COLUMN].duplicated().any():
        raise ValueError("Competition training IDs must be unique and present")
    split = make_development_split(frame, **{
        key: config[key]
        for key in ("holdout_fraction", "split_salt", "development_folds", "seed")
    })
    development = frame.loc[~split.holdout, [ID_COLUMN, *PROMPT_COLUMNS]].copy()
    development["label"] = split.labels
    validation_mask = split.folds == fold
    training, validation = development.loc[~validation_mask], development.loc[validation_mask]
    if (len(training), len(validation)) != counts:
        raise ValueError(f"Unexpected F{fold} row counts: {len(training)}, {len(validation)}")
    development_groups = split.groups[~split.holdout]
    if set(development_groups[~validation_mask]) & set(development_groups[validation_mask]):
        raise ValueError(f"F{fold} train and validation Prompt groups overlap")
    return training.reset_index(drop=True), validation.reset_index(drop=True)


def _turns(raw: object) -> list[str]:
    if pd.isna(raw):
        return []
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        value = raw
    turns = value if isinstance(value, list) else [value]
    return [str(turn) if turn is not None else "" for turn in turns]


def _render(turns: list[tuple[str, str, str]], swap: bool = False, rubric: str = "") -> str:
    turns = [(q, b, a) for q, a, b in turns] if swap else turns
    body = "\n\n".join(
        f"Turn {i}\nQuestion:\n{q}\nResponse A:\n{a}\nResponse B:\n{b}"
        for i, (q, a, b) in enumerate(turns, start=1)
    )
    instruction = "Predict the human preference between the two responses."
    if rubric:
        instruction += f"\n{rubric}"
    return f"{instruction}\n\n{body}\n\nPreference:"


def _head_tail(text: str, length: int) -> str:
    if len(text) <= length:
        return text
    if not length:
        return ""
    head, tail = (length + 1) // 2, length // 2
    end = text[-tail:] if tail else ""
    return f"{text[:head]}\n[…]\n{end}"


@dataclass(frozen=True)
class PackedPreference:
    input_ids: list[int]
    label: int
    truncated: bool
    retained_turns: int


class PreferenceEncoder:
    """Keep the same source spans under both tokenizers and both answer orders."""

    def __init__(self, tokenizer, comparison_tokenizer, max_tokens: int = 1024, *, rubrics=("",)):
        self.tokenizer = tokenizer
        self.tokenizers = (tokenizer, comparison_tokenizer) if comparison_tokenizer is not None else (tokenizer,)
        self.max_tokens = max_tokens
        self.rubrics = tuple(dict.fromkeys(rubrics))
        if not self.rubrics:
            raise ValueError("At least one rubric must be reserved in the input budget")

    @staticmethod
    def _token_ids(tokenizer, text: str) -> list[int]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        return [tokenizer.bos_token_id, *ids] if tokenizer.bos_token_id is not None else ids

    def _fits(self, turns: list[tuple[str, str, str]]) -> bool:
        return all(
            len(self._token_ids(tokenizer, _render(turns, swap=order, rubric=rubric))) <= self.max_tokens
            for order in (False, True)
            for rubric in self.rubrics
            for tokenizer in self.tokenizers
        )

    def retain_turns(self, prompt: str, a: str, b: str) -> tuple[list[tuple[str, str, str]], bool]:
        turns = list(zip_longest(_turns(prompt), _turns(a), _turns(b), fillvalue=""))
        if not turns:
            raise ValueError("A preference row needs turns")
        start = 0
        while start < len(turns) - 1 and not self._fits(turns[start:]):
            start += 1
        kept = turns[start:]
        truncated = start > 0
        if not self._fits(kept):
            question, answer_a, answer_b = kept[0]
            # Use a common character budget for actual source spans. Tokenizers
            # only decide whether those exact spans fit each model's limit.
            lo, hi = 0, max(len(question) * 5, len(answer_a) * 3, len(answer_b) * 3)
            kept = [("", "", "")]
            while lo <= hi:
                budget = (lo + hi) // 2
                candidate = [(
                    _head_tail(question, budget // 5),
                    _head_tail(answer_a, 2 * budget // 5),
                    _head_tail(answer_b, 2 * budget // 5),
                )]
                if self._fits(candidate):
                    kept = candidate
                    lo = budget + 1
                else:
                    hi = budget - 1
            truncated = True
        return kept, truncated

    def tokenize(self, turns: list[tuple[str, str, str]], *, swap: bool = False, rubric: str = "") -> list[int]:
        if rubric not in self.rubrics:
            raise ValueError("Rubric was not reserved in the shared input budget")
        ids = self._token_ids(self.tokenizer, _render(turns, swap=swap, rubric=rubric))
        if not ids or len(ids) > self.max_tokens:
            raise ValueError("The shared input template exceeds the token limit")
        return ids

    def encode(self, prompt: str, a: str, b: str, label: int, *, swap: bool = False) -> PackedPreference:
        if label not in range(len(LABEL_COLUMNS)):
            raise ValueError("A preference row needs an A/B/tie label")
        kept, truncated = self.retain_turns(prompt, a, b)
        ids = self.tokenize(kept, swap=swap)
        return PackedPreference(ids, (1 - label if swap and label != 2 else label), truncated, len(kept))


def score_f0_rows(validation: pd.DataFrame, predictions: pd.DataFrame) -> float:
    """Require one complete A/B/tie probability row per supplied validation ID."""
    if list(predictions.columns) != [ID_COLUMN, *LABEL_COLUMNS]:
        raise ValueError("Predictions must have ID followed by the A, B, tie probability columns")
    if (not predictions[ID_COLUMN].is_unique or len(predictions) != len(validation)
            or set(predictions[ID_COLUMN]) != set(validation[ID_COLUMN])):
        raise ValueError("Prediction IDs must match the validation IDs exactly")
    probabilities = predictions.set_index(ID_COLUMN).loc[validation[ID_COLUMN], list(LABEL_COLUMNS)]
    return multiclass_log_loss(validation["label"].to_numpy(), probabilities.to_numpy(dtype=np.float64))
