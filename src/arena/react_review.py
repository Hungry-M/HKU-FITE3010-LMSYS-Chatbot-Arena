"""Build matched input pairs for evidence-assisted preference review."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re

from arena.llm_f0 import PreferenceEncoder, _turns
from arena.qwen_reread import middle_window

JSON_REQUEST = re.compile(
    r"\b(?:return|output|respond|reply|provide|format|give|produce|generate)\s+"
    r"(?:me\s+)?(?:(?:with|in|as|into|the|a|an|only|valid|raw)\s+)*"
    r"(?:(?:answers?|results?|output|data|it)\s+(?:to|in|as)\s+(?:an?\s+)?)?"
    r"(?:list\s+of\s+)?(?:valid\s+)?json\b"
    r"|(?:输出|返回|回复)\s*(?:一个|合法的|有效的)?\s*JSON\b", re.I,
)
FIELDS = re.compile(r"\b(?:keys|fields|properties)\s*[: ]\s*([^.!?\n]{1,120})", re.I)
QUOTED_NAME = re.compile(r"""[\x60"']([A-Za-z_][\w.-]{0,47})[\x60"']""")
LIST_REQUEST = re.compile(
    r"\b(?:list|give|provide|write|include|exactly|create|suggest|generate)\s+(?:exactly\s+)?"
    r"(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:numbered\s+|bullet\s+)?(?:items|points|bullets|examples|steps|tips|reasons|ideas)\b", re.I,
)
NUMBERS = dict(zip("one two three four five six seven eight nine ten".split(), range(1, 11)))
LIST_MARKER = re.compile(r"^ {0,2}(?:[-+*]|\d{1,3}[.)])\s+\S", re.M)
PRESERVE = re.compile(
    r"\b(?:keep|retain|preserve|do not (?:rename|change))\b[^.!?\n]{0,95}"
    r"\b(?:function|variable|identifier|name|quote|verbatim)\w*\b[^.!?\n]{0,95}", re.I,
)


@dataclass(frozen=True)
class Observation:
    action: str
    sides: tuple[str, str]

    def text(self, swap: bool) -> str:
        a, b = self.sides[::-1] if swap else self.sides
        return f"Tool observation ({self.action}):\nResponse A: {a}\nResponse B: {b}\n\n"


def _last(value):
    turns = _turns(value)
    return turns[-1] if turns else ""


def _reject_constant(value):
    raise ValueError(value)


def _json_status(answer, fields):
    try:
        parsed = json.loads(answer, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return "not valid JSON"
    if not fields:
        return "valid JSON"
    if not isinstance(parsed, dict):
        return "valid JSON, but not an object with the requested fields"
    missing = sum(field not in parsed for field in fields)
    return f"valid JSON object; {missing} of {len(fields)} requested fields missing"


def inspect_constraints(row):
    question = _last(row.prompt)
    answers = (_last(row.response_a), _last(row.response_b))
    if JSON_REQUEST.search(question):
        field_match = FIELDS.search(question)
        fields = set(QUOTED_NAME.findall(field_match[1])) if field_match else set()
        return Observation("json", tuple(_json_status(answer, fields) for answer in answers))
    match = LIST_REQUEST.search(question)
    if match:
        value = match[1].lower()
        count = NUMBERS[value] if value in NUMBERS else int(value)
        marked = [len(LIST_MARKER.findall(answer)) for answer in answers]
        if any(marked):
            return Observation("list", tuple(
                f"{actual} marked list items; {count} requested" for actual in marked
            ))
    match = PRESERVE.search(question)
    if match:
        names = set(QUOTED_NAME.findall(match[0]))
        if names:
            present = [sum(bool(re.search(rf"(?<!\w){re.escape(name)}(?!\w)", answer))
                           for name in names) for answer in answers]
            return Observation("literal", tuple(
                f"{count} of {len(names)} explicitly named literals found" for count in present
            ))
    return None


def _reread_evidence(result):
    return [(edit["side"], edit["replacement_ids"], edit["source_chars"])
            for edit in result[2]["edits"]]


def prepare_inputs(tokenizer, row, rubrics, max_tokens):
    """Build first-pass, matched control, and evidence pairs with a shared dialogue."""
    topic = rubrics[row.topic] if row.topic != "general" else ""
    generic = rubrics["material_errors"]
    tailored = f"{generic}\n{topic}" if topic else generic
    observation = inspect_constraints(row)
    evidence = ([tokenizer.encode(observation.text(swap), add_special_tokens=False)
                 for swap in (False, True)] if observation else None)
    reserve = max(map(len, evidence)) if evidence else 0
    encoder = PreferenceEncoder(tokenizer, None, max_tokens - reserve,
                                rubrics=("", topic, generic, tailored))
    turns, _ = encoder.retain_turns(row.prompt, row.response_a, row.response_b)
    pairs = {}
    for name, rubric in (("original", ""), ("routed", topic),
                         ("generic", generic), ("tailored", tailored)):
        pairs[name] = [encoder.tokenize(turns, swap=swap, rubric=rubric) for swap in (False, True)]
    pairs["react"] = pairs["placebo"] = pairs["generic"]
    pairs["react_routed"] = pairs["tailored"]
    if observation:
        # Prefix after the optional BOS and leave the core and classification suffix intact.
        filler = tokenizer.encode(" [observation withheld]", add_special_tokens=False)
        if not filler:
            raise ValueError("Tokenizer cannot encode the observation control")
        prefix = int(tokenizer.bos_token_id is not None)

        def insert(pair, blocks):
            return [ids[:prefix] + block + ids[prefix:]
                    for ids, block in zip(pair, blocks, strict=True)]

        placebo = [(filler * ((len(ids) + len(filler) - 1) // len(filler)))[:len(ids)]
                   for ids in evidence]
        pairs["react"] = insert(pairs["generic"], evidence)
        pairs["react_routed"] = insert(pairs["tailored"], evidence)
        pairs["placebo"] = insert(pairs["generic"], placebo)
        return pairs, {"action": observation.action, "sides": observation.sides}

    reread = middle_window(tokenizer, encoder, row, generic)
    if reread:
        custom = reread if generic == tailored else middle_window(tokenizer, encoder, row, tailored)
        if custom and _reread_evidence(reread) == _reread_evidence(custom):
            pairs["react"], pairs["react_routed"] = reread[1], custom[1]
            return pairs, {"action": "reread", "edits": reread[2]["edits"]}
    return pairs, {"action": "none"}
