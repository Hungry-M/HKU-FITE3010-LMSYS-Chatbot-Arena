"""Measure how each answer carries through explicit literals in the prompt."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from arena.data import PROMPT_COLUMNS
from arena.text_features import decode_text

LITERAL_KINDS = ("number", "amount", "identifier")
LITERAL_COLUMNS = tuple(
    column
    for kind in LITERAL_KINDS
    for column in (
        f"prompt_literal_{kind}_count", f"a_literal_{kind}_coverage", f"b_literal_{kind}_coverage",
        f"diff_literal_{kind}_coverage",
    )
)
NUMBER_TEXT = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
NUMBER = re.compile(rf"(?<![\w.])({NUMBER_TEXT})(?!\w|\.\d)")
UNITS = r"GHz|MHz|kHz|Hz|mL|ml|kg|mg|µg|μg|ug|km|cm|mm|ns|ms|min|USD|°C|°F|[gmlLsh%]"
AMOUNT = re.compile(rf"(?<![\w.])({NUMBER_TEXT})[ \t\u00a0]*({UNITS})(?!\w)")
IDENTIFIER_TEXT = r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
PROMPT_IDENTIFIER = re.compile(
    rf"`({IDENTIFIER_TEXT})`|[\x22']({IDENTIFIER_TEXT})[\x22']\s*:|\b({IDENTIFIER_TEXT})(?=\()"
)
ANSWER_IDENTIFIER = re.compile(rf"\b{IDENTIFIER_TEXT}\b")
UNIT_ALIASES = {"ug": "µg", "μg": "µg", "mL": "ml", "l": "L"}


def normalize_number(raw):
    integer, _, fraction = raw.lstrip("+-").replace(",", "").partition(".")
    integer, fraction = integer.lstrip("0") or "0", fraction.rstrip("0")
    sign = "-" if raw.startswith("-") and (integer != "0" or fraction) else ""
    return f"{sign}{integer}.{fraction}" if fraction else f"{sign}{integer}"


def measurable_literals(text):
    amounts = {(normalize_number(value), UNIT_ALIASES.get(unit, unit)) for value, unit in AMOUNT.findall(text)}
    numbers = {normalize_number(value) for value in NUMBER.findall(text)}
    numbers.update(value for value, _ in amounts)
    return numbers, amounts


def answer_identifiers(text):
    identifiers = set(ANSWER_IDENTIFIER.findall(text))
    return identifiers.union(part for token in identifiers for part in token.split("."))


def extract_prompt_literals(frame):
    features = np.zeros((len(frame), len(LITERAL_COLUMNS)), dtype=np.float32)
    for index, raw in enumerate(frame.loc[:, list(PROMPT_COLUMNS)].itertuples(index=False, name=None)):
        prompt = decode_text(raw[0])
        numbers, amounts = measurable_literals(prompt)
        marked = {first or second or third for first, second, third in PROMPT_IDENTIFIER.findall(prompt)}
        required = (numbers, amounts, marked)
        if not any(required):
            continue
        a, b = (decode_text(value) for value in raw[1:])
        a_numbers, a_amounts = measurable_literals(a) if numbers else (set(), set())
        b_numbers, b_amounts = measurable_literals(b) if numbers else (set(), set())
        a_values = (a_numbers, a_amounts, answer_identifiers(a) if marked else set())
        b_values = (b_numbers, b_amounts, answer_identifiers(b) if marked else set())
        for offset, (expected, left, right) in enumerate(zip(required, a_values, b_values, strict=True)):
            count = len(expected)
            if count:
                a_coverage, b_coverage = len(expected & left) / count, len(expected & right) / count
                features[index, offset * 4:(offset + 1) * 4] = count, a_coverage, b_coverage, a_coverage - b_coverage
    return pd.DataFrame(features, columns=LITERAL_COLUMNS, index=frame.index)
