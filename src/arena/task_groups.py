"""Frozen, label-free groups for ML, PE, and Fusion comparisons."""

from bisect import bisect_left
import re
from unicodedata import normalize


GROUPING_VERSION = "lmsys-grouping-v1"
LENGTH_LIMITS = (1500, 4500, 12000)
LENGTH_GROUPS = ("short", "medium", "long", "tail")
GENERAL = "general_mixed"

TASK_CUES = {
    "code_debug": re.compile(
        r"\b(?:write|implement|generate|provide|create|debug|fix|refactor|review|explain)"
        r"\s+(?:[\w+#.-]+\s+){0,6}(?:code|function|script|program|sql query|regex|stack trace|exception)\b"
        r"|\b(?:debug|refactor) (?:this|the|my)\b"
        r"|(?:编写|实现|生成|修复|调试|重构|解释).{0,12}(?:代码|程序|脚本|函数|正则|报错|异常|查询语句)"
    ),
    "math_reasoning": re.compile(
        r"\b(?:calculate|compute|derive|differentiate|integrate|factorize)"
        r"\s+(?:[\w-]+\s+){0,6}(?:sum|area|volume|probability|derivative|integral|limit|value|matrix|determinant)\b"
        r"|\b(?:solve for|solve (?:this|the) (?:equation|inequality|system)|prove that|verify (?:the|this) proof)\b"
        r"|\b(?:what is|calculate|compute)\s+[-+]?\d+(?:\.\d+)?\s*[*+×÷/−-]\s*\d"
        r"|(?:求解|解出).{0,10}(?:方程|不等式)|(?:计算|求).{0,10}(?:面积|概率|积分|导数|极限)"
        r"|证明.{0,8}(?:定理|等式|不等式|成立)"
    ),
    "source_transform": re.compile(
        r"\b(?:summari[sz]e|translate|paraphrase|proofread|rewrite|rephrase)"
        r"\s+(?:this|the|my|these|below|following|into|from|[\w-]+ to)\b"
        r"|\b(?:extract|convert|format)\s+(?:this|the following|these|the given)\b"
        r"|(?:翻译|总结|摘要|润色|改写|提取|转换).{0,10}(?:下面|以下|上面|上述|这[段篇个份些]|成中文|成英文|为中文|为英文)"
    ),
    "creative_ideation": re.compile(
        r"\b(?:write|compose|draft|tell|invent|create)"
        r"\s+(?:[\w-]+\s+){0,6}(?:story|poem|song|lyrics|screenplay|sketch|joke|fiction|slogan|tagline)\b"
        r"|\b(?:brainstorm|come up with (?:some |new )?ideas|give me (?:some |new )?ideas)\b"
        r"|(?:(?<![改重抄编])写|创作|编(?:个|一)|构思).{0,10}(?:故事|小说|剧本|笑话|歌词|诗|口号|标语)"
        r"|(?:头脑风暴|给我一些创意)"
    ),
}
TASK_GROUPS = (*TASK_CUES, GENERAL)
FENCED_BLOCK = re.compile(r"(?ms)^[ \t]*(?P<fence>\x60{3,}|~{3,})[^\n]*\n.*?^[ \t]*(?P=fence)[ \t]*$")


def length_group(prompt: list[str], answer_a: list[str], answer_b: list[str]) -> str:
    """Use the established character count across decoded turns, with inclusive cutoffs."""
    total = sum(len(turn) for turns in (prompt, answer_a, answer_b) for turn in turns)
    return LENGTH_GROUPS[bisect_left(LENGTH_LIMITS, total)]


def task_group(user_turns: list[str]) -> str:
    """Classify the last non-empty user turn, with one unambiguous cue required."""
    latest = next((turn for turn in reversed(user_turns) if turn.strip()), "")
    text = normalize("NFKC", latest).casefold()
    text = " ".join(FENCED_BLOCK.sub(" ", text).split())
    matches = [group for group, cue in TASK_CUES.items() if cue.search(text)]
    return matches[0] if len(matches) == 1 else GENERAL
