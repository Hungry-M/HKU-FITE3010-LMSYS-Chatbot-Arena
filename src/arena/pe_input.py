"""Read the mounted competition test CSV while keeping row IDs in the driver."""

import csv
import json
from pathlib import Path
import re


FIELDS = {"prompt": "prompt_turns", "response_a": "A_turns", "response_b": "B_turns"}
MOUNTS = (Path("/kaggle/input/competitions/lmsys-chatbot-arena"), Path("/kaggle/input/lmsys-chatbot-arena"))
TURN_FIELDS = (("Q", "prompt_turns"), ("A", "A_turns"), ("B", "B_turns"))
MARKER = re.compile(r"(?m)^(?=\\*(?:\[[QAB](?:[1-9][0-9]*|-)\]|BEGIN DATA|END DATA))")


def test_csv():
    for directory in MOUNTS:
        path = directory / "test.csv"
        if path.is_file():
            return path
    raise FileNotFoundError("Attach the LMSYS competition data to this Notebook.")


def iter_inputs(path):
    seen = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        columns = set(rows.fieldnames or ())
        if not {"id", *FIELDS} <= columns:
            raise ValueError("The test CSV must contain id, prompt, response_a, and response_b.")
        for row in rows:
            ident = row["id"]
            if not ident or ident in seen:
                raise ValueError("A row ID is missing or repeated.")
            seen.add(ident)
            source = {}
            for column, field in FIELDS.items():
                turns = json.loads(row[column])
                if not isinstance(turns, list) or any(not isinstance(turn, str) for turn in turns):
                    raise ValueError(f"Expected an array of text turns for {column} on row {ident}.")
                source[field] = turns
            yield ident, source


def format_turns(source):
    """Use the compact, full-text layout staged for the same-question Farm comparison."""
    blocks = []
    for field, key in TURN_FIELDS:
        turns = source[key]
        if not turns:
            blocks.append(f"[{field}-]\n")
        for index, turn in enumerate(turns, 1):
            # Escape a body line only when it could be mistaken for a boundary.
            escaped = MARKER.sub(lambda _: "\\", turn)
            blocks.append(f"[{field}{index}]\n{escaped}")
    return "BEGIN DATA\n" + "\n".join(blocks) + "\nEND DATA"


def iter_model_inputs(path, rubric):
    """Yield the ID separately from the model's complete user-message text."""
    prefix = rubric.rstrip() + "\n\n"
    for ident, source in iter_inputs(path):
        yield ident, prefix + format_turns(source)
