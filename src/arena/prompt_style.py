"""ML v1 prompt requirements, signed style differences, and reporting masks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from arena.text_features import decode_text

REQUIREMENTS = {
    "brief": re.compile(
        r"\b(?:briefly|concisely|be brief|be concise|keep it (?:short|brief)"
        r"|(?:short|brief|concise) (?:answer|response|summary)"
        r"|in (?:one|two|three|[1-3]) sentences?)\b",
        re.IGNORECASE,
    ),
    "steps": re.compile(
        r"\b(?:step[- ]by[- ]step|(?:numbered|ordered) steps"
        r"|(?:list|outline|show|explain|describe|give) (?:the )?steps)\b",
        re.IGNORECASE,
    ),
    "code": re.compile(
        r"\b(?:write|provide|generate|give|show|include) "
        r"(?:(?:me|the|some|a|an|example|sample|python|javascript|sql|java) )*"
        r"(?:code|script|program|function)\b",
        re.IGNORECASE,
    ),
}
BLANK_LINES = re.compile(r"\r?\n(?:[ \t]*\r?\n)+")
STEP_MARKER = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+)?(?:\*{1,2})?step[ \t]+[0-9]+\b",
    re.IGNORECASE | re.MULTILINE,
)
CODE_BLOCK = re.compile(
    r"^[ \t]{0,3}(?P<fence>\x60{3,}(?!\x60)|~{3,}(?!~))[^\r\n]*\r?\n"
    r"(?P<body>.*?)^[ \t]{0,3}(?P=fence)[ \t]*(?=\r?$)",
    re.MULTILINE | re.DOTALL,
)
EXTRA_DIFFERENCES = (
    "diff_paragraphs", "diff_step_markers", "diff_fenced_blocks", "diff_code_share",
)
INTERACTIONS = (
    ("brief", "log_char_ratio"),
    ("brief", "diff_paragraphs"),
    ("steps", "diff_bullet_lines"),
    ("steps", "diff_step_markers"),
    ("code", "diff_fenced_blocks"),
    ("code", "diff_code_share"),
)


@dataclass(frozen=True)
class PromptStyle:
    extra_differences: pd.DataFrame
    requirements: pd.DataFrame
    interactions: pd.DataFrame
    total_chars: np.ndarray
    multi_turn: np.ndarray
    contains_code: np.ndarray


def _response_style(text: str) -> tuple[int, int, int, float]:
    paragraphs = sum(bool(block.strip()) for block in BLANK_LINES.split(text))
    steps = sum(1 for _ in STEP_MARKER.finditer(text))
    bodies = [len(match.group("body")) for match in CODE_BLOCK.finditer(text)]
    return paragraphs, steps, len(bodies), sum(bodies) / max(len(text), 1)


def _multi_turn(raw_prompt: str) -> bool:
    try:
        parsed = json.loads(raw_prompt)
    except (TypeError, json.JSONDecodeError):
        return False
    return isinstance(parsed, list) and sum(
        bool(turn.strip()) for turn in parsed if isinstance(turn, str)
    ) >= 2


def build_prompt_style(frame: pd.DataFrame, pair: pd.DataFrame) -> PromptStyle:
    """Compute row-local features in the same positional order as pair_features."""
    prompts = [decode_text(value) for value in frame["prompt"]]
    texts_a = [decode_text(value) for value in frame["response_a"]]
    texts_b = [decode_text(value) for value in frame["response_b"]]
    match_text = [" ".join(prompt.split()) for prompt in prompts]
    flags = pd.DataFrame({
        name: np.array([bool(pattern.search(text)) for text in match_text], dtype=np.float32)
        for name, pattern in REQUIREMENTS.items()
    }, index=pair.index)

    style_a = np.asarray([_response_style(text) for text in texts_a], dtype=np.float32)
    style_b = np.asarray([_response_style(text) for text in texts_b], dtype=np.float32)
    differences = pd.DataFrame(style_a - style_b, columns=EXTRA_DIFFERENCES, index=pair.index)
    sources = pd.concat([pair, differences], axis=1)
    interactions = pd.DataFrame({
        f"{flag}_x_{difference}": flags[flag] * sources[difference]
        for flag, difference in INTERACTIONS
    })
    contains_code = (style_a[:, 2] + style_b[:, 2] > 0) | np.array([
        bool(CODE_BLOCK.search(prompt)) for prompt in prompts
    ], dtype=bool)
    return PromptStyle(
        differences, flags, interactions,
        np.array([len(p) + len(a) + len(b) for p, a, b in zip(prompts, texts_a, texts_b, strict=True)]),
        np.array([_multi_turn(prompt) for prompt in frame["prompt"]], dtype=bool),
        contains_code,
    )


def subset_masks(style: PromptStyle, labels: np.ndarray, long_text_chars: int) -> dict[str, np.ndarray]:
    flags = style.requirements.astype(bool)
    return {
        **{name: flags[name].to_numpy() for name in flags},
        "no_requirement": ~flags.any(axis=1).to_numpy(),
        "tie": labels == 2,
        "decisive": labels != 2,
        "long_text": style.total_chars >= long_text_chars,
        "multi_turn": style.multi_turn,
        "contains_code": style.contains_code,
    }
