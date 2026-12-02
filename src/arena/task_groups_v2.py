"""Experimental fallback cues for prompts with no match under the frozen v1 rules."""

import re
from unicodedata import normalize

from .task_groups import FENCED_BLOCK, GENERAL, TASK_CUES


GROUPING_VERSION = "lmsys-grouping-v2-candidate"

EXTRA_CUES = {
    "code_debug": re.compile(
        r"\b(?:example|implementation|snippet|source code)\b.{0,40}"
        r"\b(?:in|using|with)\s+(?:python|javascript|typescript|java|cpp|c\+\+|rust|go|sql|bash|matlab)(?!\w)"
        r"|\b(?:how (?:do|can|should) (?:i|we)|please|could you)\s+(?:implement|debug|refactor)\b"
        r"|\b(?:fix|resolve|debug|explain)\s+(?:this|my|the following)\s+(?:\w+\s+){0,3}(?:traceback|compile error|runtime error)\b"
        r"|(?:用|使用).{1,16}(?:写出|写个|编写).{0,10}(?:例子|示例|实现)"
    ),
    "source_transform": re.compile(
        r"\b(?:make|turn)\s+(?:this|that|it|the previous (?:answer|text|draft))\s+"
        r"(?:better|clearer|shorter|longer|simpler|more concise|into (?:a table|json|csv))\b"
        r"|\b(?:shorten|condense|polish|edit|abbreviate)\s+(?:this|that|it|the following|the (?:text|passage|draft))\b"
        r"|\b(?:proper|correct) way to abbreviate\b"
        r"|^(?:too long|shorter please|make it shorter)[.!]?$"
        r"|(?:把|将)(?:上面|上述|这[段篇些]).{0,14}(?:压缩|简化|缩短|润色|排成表格)"
    ),
    "creative_ideation": re.compile(
        r"\b(?:write|draft|create|invent|compose)\s+(?:[\w-]+\s+){0,6}"
        r"(?:dialogue|dialog|conversation|monologue|scene|character profile|worldbuilding outline)\b"
        r"|\b(?:suggest|generate|brainstorm|give me|i need)\s+(?:[\w-]+\s+){0,5}ideas\b"
        r"|\b(?:let'?s|can we|i want to)\s+(?:have\s+(?:a\s+)?(?:little\s+)?)?role[ -]?play\b"
        r"|\b(?:design|draft|create)\s+(?:[\w-]+\s+){0,5}(?:lesson plan|class|workshop|game scenario)\b"
        r"|(?:写|创作|设计).{0,10}(?:虚构对话|独白|人物设定|世界观|教案|课程方案)"
    ),
}

CONTINUATION = re.compile(
    r"^(?:"
    r"(?:don'?t|do not)\s+use\b.{1,90}\b(?:instead|from|by)\b"
    r"|(?:(?:now|also)\s+)?(?:add|change|replace|remove|keep|update)\b.{1,80}\b"
    r"(?:instead|the previous|the same|the above|it|this)\b"
    r"|(?:接着|继续)(?:上面|上一轮|刚才)"
    r")"
)


def normalize_turn(turn: str) -> str:
    return " ".join(FENCED_BLOCK.sub(" ", normalize("NFKC", turn).casefold()).split())


def task_group(user_turns: list[str]) -> str:
    turns = [turn for turn in user_turns if turn.strip()]
    if not turns:
        return GENERAL
    latest = normalize_turn(turns[-1])
    original = [name for name, cue in TASK_CUES.items() if cue.search(latest)]
    if original:
        return original[0] if len(original) == 1 else GENERAL

    extra = [name for name, cue in EXTRA_CUES.items() if cue.search(latest)]
    if extra:
        return extra[0] if len(extra) == 1 else GENERAL

    if len(turns) > 1 and CONTINUATION.search(latest):
        previous = normalize_turn(turns[-2])
        earlier = [name for name, cue in TASK_CUES.items() if cue.search(previous)]
        if len(earlier) == 1:
            return earlier[0]
    return GENERAL
