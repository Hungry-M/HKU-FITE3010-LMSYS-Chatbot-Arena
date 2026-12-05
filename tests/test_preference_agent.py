import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from arena.preference_agent import PreferenceAgent, answer_orders_disagree, order_mean
from arena.qwen_prompt_router import route
from scripts import run_qwen_r_review as runner

PROFILE = json.loads((Path(__file__).parents[1] / "configs/preference_agent.json").read_text(encoding="utf-8"))


class Backend:
    def __init__(self, first):
        self.first = first
        self.prepared = 0
        self.calls = []

    def prepare(self, prompt, a, b, *, instruction, rubrics):
        self.prepared += 1
        assert instruction == PROFILE["instruction"]
        assert rubrics == tuple(PROFILE["rubrics"].values())

        def score(rubric):
            self.calls.append(rubric)
            if not rubric:
                return self.first
            if rubric == PROFILE["rubrics"]["math"]:
                return [[.8, .1, .1], [.1, .8, .1]]
            return [[.7, .1, .2], [.1, .7, .2]]

        return score


def test_specialized_and_low_confidence_review_share_the_generic_baseline():
    conflict = [[.7, .2, .1], [.6, .3, .1]]
    for confidence, expected in ((.60, "math"), (.52, "material_errors")):
        backend = Backend(conflict)
        classifier = SimpleNamespace(classes_=np.array(["math", "general"]),
                                     predict_proba=lambda _: np.array([[confidence, 1 - confidence]]))
        thresholds = {"min_probability": .55, "min_margin": .15}
        def classify(prompt):
            return route(classifier, pd.Series([prompt]), thresholds, ("math",))[0]

        agent = PreferenceAgent(backend, PROFILE, classify)
        result = agent.predict("Question", "A", "B", policy="topic_review")
        assert result.review_rubric == expected
        assert backend.calls == ["", PROFILE["rubrics"][expected]]
        assert backend.prepared == 1

        backend.calls.clear()
        arms = agent.compare("Question", "A", "B")
        assert arms["generic_review"].review_rubric == "material_errors"
        assert arms["topic_review"].review_rubric == expected
        assert len(backend.calls) == (3 if expected == "math" else 2)
        np.testing.assert_allclose(arms["topic_review"].probabilities, result.probabilities)


def test_agreement_skips_the_topic_router_and_preserves_original():
    backend = Backend([[.7, .2, .1], [.2, .7, .1]])
    def unexpected_route(_):
        raise AssertionError("A topic signal is only needed on disagreements")

    agent = PreferenceAgent(backend, PROFILE, unexpected_route)
    arms = agent.compare("Question", "A", "B")
    assert backend.calls == [""]
    assert all(entry is arms["original"] for entry in arms.values())
    np.testing.assert_allclose(arms["original"].probabilities, [.7, .2, .1])


def test_default_profile_adds_generic_review_only_on_disagreement():
    backend = Backend([[.7, .2, .1], [.6, .3, .1]])
    agent = PreferenceAgent(backend, PROFILE)
    result = agent.predict("Question", "A", "B")
    assert result.review_rubric == "material_errors"
    assert backend.calls == ["", PROFILE["rubrics"]["material_errors"]]


def test_raw_vote_and_gate_respect_answer_swapping_even_with_exact_ties():
    raw = np.array([[[.45, .45, .10], [.40, .40, .20]],
                    [[.36, .36, .28], [.40, .50, .10]],
                    [[.15, .30, .55], [.25, .25, .50]]])
    np.testing.assert_array_equal(answer_orders_disagree(raw), [False, True, False])
    np.testing.assert_array_equal(answer_orders_disagree(raw), answer_orders_disagree(raw[:, ::-1]))
    np.testing.assert_allclose(order_mean(raw)[:, [1, 0, 2]], order_mean(raw[:, ::-1]))


@pytest.mark.parametrize("sharded", [False, True])
def test_runner_resumes_without_rescoring_and_applies_review_budget(tmp_path, monkeypatch, sharded):
    monkeypatch.setitem(sys.modules, "torch",
                        SimpleNamespace(cuda=SimpleNamespace(get_device_name=lambda _: "mock GPU")))
    monkeypatch.setattr(runner, "verify_snapshot", lambda _: None)
    monkeypatch.setattr(runner, "verify_adapter", lambda _: {})
    monkeypatch.setattr(runner, "version", lambda _: "test")
    calls = []
    def forward(batch):
        rubric = b"Check for errors" in bytes(batch[0])
        calls.append(rubric)
        if rubric:
            return [[.8, .1, .1], [.1, .8, .1]]
        conflict = b"Conflict" in bytes(batch[0])
        return [[.6, .3, .1], [.55, .35, .1] if conflict else [.3, .6, .1]]

    tokenizer = SimpleNamespace(bos_token_id=None, encode=lambda text, **options: list(text.encode()))
    monkeypatch.setattr(runner, "load_qwen_r", lambda *_: (tokenizer, forward))
    data = pd.DataFrame({"id": [1, 2, 3, 4], "prompt": ["Conflict", "Conflict again", "Easy", "Also easy"],
                         "response_a": ["A"] * 4, "response_b": ["B"] * 4, "label": [0] * 4})
    lock = {"max_tokens": 512, "agent_config": PROFILE, "topic_status": {"enabled": False},
            "bootstrap_resamples": 500, "bootstrap_seed": 42, "confidence": .95,
            "adopt_if_delta_ci_upper_below": 0., "max_review_rate": .25}
    args = SimpleNamespace(snapshot=tmp_path, adapter=tmp_path, limit=1 if sharded else 2, shard=None)
    if sharded:
        for shard in (0, 1):
            args.shard = shard
            runner.run(data, lock, tmp_path, args, None)
        with pytest.raises(ValueError, match="locked IDs"):
            runner.finalize_shards(data, lock, tmp_path)
        for shard in (0, 1):
            args.shard = shard
            runner.run(data, lock, tmp_path, args, None)
        runner.finalize_shards(data, lock, tmp_path)
    else:
        runner.run(data, lock, tmp_path, args, None)
        assert not (tmp_path / "policy-result.json").exists()
        runner.run(data, lock, tmp_path, args, None)
    result = json.loads((tmp_path / "policy-result.json").read_text(encoding="utf-8"))
    assert result["reviewed"] == 2
    assert result["scores"]["generic_review"] < result["scores"]["original"]
    assert result["selected_policy"] == "original"
    runner.run(data, lock, tmp_path, args, None)
    assert calls == [False, True, False, True, False, False]
