"""Interpretable response-level and A/B-pair features."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

import numpy as np
import pandas as pd

WORD_PATTERN = re.compile(r"[A-Za-z0-9']+")
REFUSAL_PATTERNS = (
    "i can't",
    "i cannot",
    "i'm unable",
    "i am unable",
    "cannot assist",
    "can't help",
    "as an ai",
    "i apologize",
    "i'm sorry",
)
HEDGING_PATTERNS = (
    "however",
    "it depends",
    "generally",
    "may ",
    "might ",
    "could ",
)


def decode_text(value: object) -> str:
    """Decode Kaggle's JSON-list text fields into joined plain text."""

    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value
    else:
        parsed = value
    if isinstance(parsed, list):
        return "\n".join(str(item) for item in parsed)
    return str(parsed)


def _word_set(text: str) -> set[str]:
    return {match.group(0).lower() for match in WORD_PATTERN.finditer(text)}


def response_stats(texts: Sequence[object]) -> pd.DataFrame:
    """Compute numeric statistics for one side of a comparison."""

    parsed = pd.Series([decode_text(value) for value in texts], dtype=object)
    chars = parsed.str.len().astype(float)
    word_lists = parsed.map(WORD_PATTERN.findall)
    words = word_lists.map(len).astype(float)
    unique_words = word_lists.map(lambda values: len({value.lower() for value in values})).astype(float)
    denominator = np.maximum(chars.to_numpy(), 1.0)
    refusal_counts = sum(
        parsed.str.lower().str.contains(pattern, regex=False).astype(float)
        for pattern in REFUSAL_PATTERNS
    )
    hedging_counts = sum(
        parsed.str.lower().str.contains(pattern, regex=False).astype(float)
        for pattern in HEDGING_PATTERNS
    )

    return pd.DataFrame(
        {
            "chars": chars,
            "words": words,
            "lines": parsed.str.count(r"\n") + 1.0,
            "code_fences": parsed.str.count("```").astype(float) / 2.0,
            "bullet_lines": parsed.str.count(
                r"(?m)^\s*(?:[-*+\u2022]|\d+[.)])\s+"
            ).astype(float),
            "headings": parsed.str.count(r"(?m)^\s*#{1,6}\s").astype(float),
            "question_marks": parsed.str.count(r"\?").astype(float),
            "exclamations": parsed.str.count(r"!").astype(float),
            "digits": parsed.str.count(r"\d").astype(float),
            "digit_ratio": parsed.str.count(r"\d").astype(float) / denominator,
            "non_ascii_ratio": parsed.map(
                lambda text: sum(ord(character) > 127 for character in text)
                / max(len(text), 1)
            ).astype(float),
            "unique_word_ratio": unique_words / np.maximum(words, 1.0),
            "avg_word_length": chars / np.maximum(words, 1.0),
            "refusal_count": refusal_counts.astype(float),
            "hedging_count": hedging_counts.astype(float),
        }
    )


def pair_features(
    prompts: Sequence[object],
    responses_a: Sequence[object],
    responses_b: Sequence[object],
) -> tuple[pd.DataFrame, list[str]]:
    """Build A/B-side, difference, and similarity features."""

    prompt_text = pd.Series([decode_text(value) for value in prompts], dtype=object)
    a_text = pd.Series([decode_text(value) for value in responses_a], dtype=object)
    b_text = pd.Series([decode_text(value) for value in responses_b], dtype=object)

    prompt_stats = response_stats(prompt_text).add_prefix("prompt_")
    stats_a = response_stats(a_text).add_prefix("a_")
    stats_b = response_stats(b_text).add_prefix("b_")
    output = pd.concat((prompt_stats, stats_a, stats_b), axis=1)

    for column in stats_a.columns:
        base = column.removeprefix("a_")
        a_values = stats_a[column].to_numpy()
        b_values = stats_b[f"b_{base}"].to_numpy()
        output[f"diff_{base}"] = a_values - b_values
        output[f"absdiff_{base}"] = np.abs(a_values - b_values)

    output["log_char_ratio"] = np.log1p(stats_a["a_chars"]) - np.log1p(
        stats_b["b_chars"]
    )
    output["same_response"] = (a_text == b_text).astype(float)

    word_sets_a = a_text.map(_word_set)
    word_sets_b = b_text.map(_word_set)
    prompt_sets = prompt_text.map(_word_set)
    output["response_jaccard"] = [
        len(left & right) / max(len(left | right), 1)
        for left, right in zip(word_sets_a, word_sets_b, strict=True)
    ]
    output["prompt_response_a_jaccard"] = [
        len(prompt & response) / max(len(prompt | response), 1)
        for prompt, response in zip(prompt_sets, word_sets_a, strict=True)
    ]
    output["prompt_response_b_jaccard"] = [
        len(prompt & response) / max(len(prompt | response), 1)
        for prompt, response in zip(prompt_sets, word_sets_b, strict=True)
    ]

    feature_names = output.columns.tolist()
    numeric = output.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        bad_columns = numeric.columns[numeric.isna().any()].tolist()
        raise ValueError(f"Non-numeric or missing pair features: {bad_columns}")
    return numeric.astype(np.float32), feature_names
