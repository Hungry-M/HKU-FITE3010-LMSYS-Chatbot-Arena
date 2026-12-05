from contextlib import closing
import json
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from arena import qwen_prompt_experiment as experiment
from arena.llm_f0 import PreferenceEncoder, _render
from arena.qwen_prompt_router import route


class CharacterTokenizer:
    bos_token_id = None

    def encode(self, text, *, add_special_tokens):
        return list(map(ord, text))


def test_templates_share_retained_dialogue_under_both_orders():
    rubrics = ("", "Check meaningful errors.")
    encoder = PreferenceEncoder(CharacterTokenizer(), None, 240, rubrics=rubrics)
    fixed, truncated = encoder.retain_turns('["Earlier", "Question"]', json.dumps(["First", "A" * 500]),
                                            json.dumps(["Other", "B" * 500]))
    assert truncated and fixed[0][0] == "Question"
    for swapped in (False, True):
        original = _render(fixed, swap=swapped)
        modified = _render(fixed, swap=swapped, rubric=rubrics[1])
        assert modified.replace("\n" + rubrics[1], "", 1) == original
        assert modified.endswith("Preference:")
        assert len(encoder.tokenize(fixed, swap=swapped, rubric=rubrics[1])) <= 240


def test_swap_average_and_confidence_fallback():
    raw = np.array([[0.6, 0.1, 0.3], [0.2, 0.7, 0.1]])
    np.testing.assert_allclose(experiment.score_pair(lambda _: raw, [0], [1]), [0.65, 0.15, 0.2])
    model = SimpleNamespace(
        classes_=np.array(["code", "general", "math"]),
        predict_proba=lambda prompts: np.array([[.8, .1, .1], [.56, .42, .02], [.1, .1, .8]]),
    )
    decisions = route(model, pd.Series(['["code"]', '["short"]', '["math"]']),
                      {"min_probability": .55, "min_margin": .15}, ("code",))
    assert decisions.tolist() == ["code", "general", "general"]


def test_interrupted_transaction_rolls_back_and_does_not_duplicate(tmp_path):
    path = tmp_path / "screen.sqlite3"
    manifest = {"stage": "screen", "sample_ids": [1, 2]}
    first = ("original", 1, "[0.5,0.3,0.2]", .01, 20, 0)
    second = ("original", 2, "[0.2,0.3,0.5]", .02, 25, 0)
    with closing(experiment.open_checkpoint(path, manifest, resume=False)) as db:
        experiment.commit_predictions(db, [first])
        with pytest.raises(sqlite3.IntegrityError):
            experiment.commit_predictions(db, [second, first])
    crash = subprocess.run(
        [sys.executable, "-c",
         "import os, sqlite3, sys\n"
         "db = sqlite3.connect(sys.argv[1])\n"
         "db.execute('INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?)', "
         "('original', 3, '[]', 0, 0, 0))\n"
         "os._exit(73)", str(path)],
        check=False,
    )
    assert crash.returncode == 73
    with closing(experiment.open_checkpoint(path, manifest, resume=True)) as db:
        assert db.execute("SELECT sample_id FROM predictions").fetchall() == [(1,)]
        experiment.commit_predictions(db, [second])
        assert db.execute("SELECT * FROM predictions ORDER BY sample_id").fetchall() == [first, second]
    with pytest.raises(ValueError, match="manifest differs"):
        experiment.open_checkpoint(path, {**manifest, "sample_ids": [1, 3]}, resume=True)


def test_resumed_pipeline_and_confirm_report(monkeypatch, tmp_path):
    design = json.loads((experiment.ROOT / "configs/qwen_r_prompt_routing.json").read_text())
    monkeypatch.setattr(experiment, "SCREEN_ROWS", 4)
    monkeypatch.setattr(experiment, "CONFIRM_ROWS", 5)
    samples = pd.DataFrame([
        {"id": i, "prompt": json.dumps([f"Question {i}"]), "response_a": '["A"]',
         "response_b": '["B"]', "label": i % 3} for i in range(51)
    ])
    monkeypatch.setattr(experiment, "runner_protocol", lambda *args: {"design": design, "runtime": "mock"})
    monkeypatch.setattr(experiment, "load_qwen_r", lambda *args: (
        CharacterTokenizer(), lambda batch: np.tile([.4, .4, .2], (len(batch), 1)),
    ))
    args = SimpleNamespace(output=tmp_path, without_router=True, adapter_dir=None, model_snapshot=None,
                           checkpoint_every=2, max_items_this_run=7, pair_batch_size=1,
                           command="smoke", resume=False)
    experiment.run_stage(args, design, samples)
    assert not (tmp_path / "smoke.json").exists()
    args.resume, args.max_items_this_run = True, 1_000
    experiment.run_stage(args, design, samples)
    for stage in ("screen", "confirm"):
        args.command, args.resume = stage, False
        experiment.run_stage(args, design, samples)
    report = json.loads((tmp_path / "confirm.json").read_text())
    assert report["rows"] == 5
    assert report["global_template"] == report["selected_arm"] == "original"
    assert report["arms"]["original"]["log_loss"] == report["arms"]["global"]["log_loss"]
