from contextlib import closing
import json
from types import SimpleNamespace

import numpy as np
import pytest

from arena.preference_agent import answer_orders_disagree, order_mean
from arena.react_review import inspect_constraints, prepare_inputs
from scripts.run_react_f0 import open_db, pair_predictions, random_ids, read_stage

RUBRICS = {"code": "Check that the code works.", "material_errors": "Check material errors."}


class ByteTokenizer:
    bos_token_id = 0

    def encode(self, text, *, add_special_tokens):
        return list(text.encode("utf-8"))

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert text.isascii()
        return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens),
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def row(prompt, a, b, topic="code"):
    return SimpleNamespace(prompt=json.dumps([prompt]), response_a=json.dumps([a]),
                           response_b=json.dumps([b]), topic=topic)


def test_json_evidence_follows_the_response_and_matches_control_budget():
    sample = row('Output JSON with keys: "city" and "country".',
                 '{"city":"Paris","country":"France"}', '{"city":"Paris"}')
    evidence = inspect_constraints(sample)
    assert evidence.sides == (
        "valid JSON object; 0 of 2 requested fields missing",
        "valid JSON object; 1 of 2 requested fields missing",
    )
    swapped = SimpleNamespace(prompt=sample.prompt, response_a=sample.response_b,
                              response_b=sample.response_a, topic=sample.topic)
    assert inspect_constraints(swapped).text(False) == evidence.text(True)
    pairs, details = prepare_inputs(ByteTokenizer(), sample, RUBRICS, 1536)
    swapped_pairs, _ = prepare_inputs(ByteTokenizer(), swapped, RUBRICS, 1536)
    assert details["action"] == "json"
    assert pairs["react"] == swapped_pairs["react"][::-1]
    assert pairs["react_routed"] == swapped_pairs["react_routed"][::-1]
    assert list(map(len, pairs["placebo"])) == list(map(len, pairs["react"]))
    assert pairs["original"] != pairs["routed"]
    assert pairs["react"] != pairs["react_routed"]


@pytest.mark.parametrize(
    ("sample", "action", "side_b"),
    [
        (row("Give three points.", "1. A\n2. B\n3. C", "- A\n- B"), "list", "2 marked list items; 3 requested"),
        (row("Keep the function name 'parse_row'.", "def parse_row:", "def parse_rows:"),
         "literal", "0 of 1 explicitly named literals found"),
        (row("Return valid JSON.", "null", '{"x":NaN}'), "json", "not valid JSON"),
    ],
)
def test_checked_constraints(sample, action, side_b):
    result = inspect_constraints(sample)
    assert result.action == action and result.sides[1] == side_b


def test_fallback_keeps_generic_and_custom_prompts_separate():
    pairs, details = prepare_inputs(ByteTokenizer(), row("Explain gravity.", "A", "B"), RUBRICS, 1536)
    assert details == {"action": "none"}
    assert pairs["react"] == pairs["generic"] == pairs["placebo"]
    assert pairs["react_routed"] == pairs["tailored"]
    assert pairs["react"] != pairs["react_routed"]


def test_discussion_of_json_does_not_request_a_json_output():
    sample = row("Write Python code that converts uploaded rows to JSON.", "Code", "Notes")
    assert inspect_constraints(sample) is None


def test_cached_first_pass_preserves_probability_order():
    calls = []
    def predict(pair):
        calls.append(pair)
        return [[.6, .3, .1], [.2, .7, .1]]

    pair = [[1], [2]]
    result = pair_predictions({"original": pair, "routed": pair}, predict, ("original", "routed"))
    assert calls == [pair]
    raw = np.asarray(result["original"]["raw"])
    assert not answer_orders_disagree(raw)
    np.testing.assert_allclose(order_mean(raw), [.65, .25, .1])


def test_checkpoints_resume_on_same_environment_and_random_budget_matches(tmp_path):
    path = tmp_path / "checkpoint.sqlite3"
    with closing(open_db(path, {"gpu": "same"})) as db, db:
        db.execute("INSERT INTO scores VALUES ('first', 1, '{}')")
    with closing(open_db(path, {"gpu": "same"})):
        assert read_stage(path, "first") == ({"gpu": "same"}, {1: {}})
    with pytest.raises(ValueError, match="runtime"):
        open_db(path, {"gpu": "different"})

    lock = {"natural": [{"id": 1}, {"id": 2}, {"id": 3}],
            "diagnostic": [{"id": 4}, {"id": 5}], "seed": 42}
    first = {i: {"disagreed": i in (2, 4)} for i in range(1, 6)}
    picked = random_ids(lock, first)
    assert len(picked & {1, 2, 3}) == len(picked & {4, 5}) == 1
    assert picked == random_ids(lock, first)

def test_summary_exports_four_main_arms_and_preserves_untriggered_scores(tmp_path, monkeypatch):
    from pathlib import Path
    import pandas as pd

    from arena.data import LABEL_COLUMNS
    from scripts import run_react_f0 as run

    rows = pd.DataFrame({
        "id": [1, 2, 3, 4], "label": [0, 2, 0, 2],
        "topic": ["code", "general", "code", "general"],
    })
    lock = {
        "natural": rows.iloc[:2][["id", "topic"]].to_dict("records"),
        "diagnostic": rows.iloc[2:][["id", "topic"]].to_dict("records"),
        "seed": 42, "router_audit": {},
    }
    key = run.fingerprint(lock)
    manifest = {"lock": key, "shards": 1, "shard": 0, "environment": {"gpu": "fixture"}}
    raw_base = {"raw": [[.6, .2, .2], [.5, .3, .2]], "tokens": [10, 10], "seconds": .1}
    raw_routed = {"raw": [[.8, .1, .1], [.4, .4, .2]], "tokens": [12, 12], "seconds": .1}
    raw_review = {"raw": [[.8, .1, .1], [.05, .9, .05]], "tokens": [16, 16], "seconds": .1}
    evidence = {"action": "json"}
    first = {i: {"scores": {"original": raw_base, "routed": raw_routed},
                 "disagreed": i in (1, 3), "evidence": evidence, "input_seconds": .01}
             for i in rows.id}
    review = {i: {"scores": {arm: raw_review for arm in
                             ("generic", "tailored", "react", "react_routed", "placebo")},
                  "evidence": evidence} for i in {1, 3} | run.random_ids(lock, first)}
    with closing(run.open_db(tmp_path / "qwen-0.sqlite3", manifest)) as db, db:
        db.executemany("INSERT INTO scores VALUES (?,?,?)",
                       [(stage, i, json.dumps(payload))
                        for stage, records in (("first", first), ("review", review))
                        for i, payload in records.items()])
    reference = pd.DataFrame([{"id": i, "arm": arm, **dict.fromkeys(LABEL_COLUMNS, 1 / 3)}
                              for i in rows.id for arm in run.REFERENCES])
    reference.to_csv(tmp_path / "reference-probabilities.csv", index=False)
    run.write_json(tmp_path / "reference.json", {"lock": key, "environment": {}})
    monkeypatch.setattr(run, "get_lock", lambda args: lock)
    monkeypatch.setattr(run, "load_data", lambda path: (None, rows))
    monkeypatch.setattr(run, "selected", lambda valid, frozen, parts: rows)
    monkeypatch.setattr(run, "bootstrap_mean_ci", lambda d, **kwargs: (d.min(), d.max(), d.mean()))
    run.summarize(SimpleNamespace(out=tmp_path, train=Path("unused"), shards=1))

    results = pd.read_csv(tmp_path / "probabilities.csv").set_index(["id", "arm"])
    for arm in run.PRIMARY:
        assert set(results.xs(arm, level="arm").index) == set(rows.id)
    np.testing.assert_allclose(results.loc[(2, "react")], results.loc[(2, "original")])
    np.testing.assert_allclose(results.loc[(2, "react_routed")], results.loc[(2, "routed")])
    np.testing.assert_allclose(results.loc[(1, "react_routed")], [.725, .1625, .1125])
