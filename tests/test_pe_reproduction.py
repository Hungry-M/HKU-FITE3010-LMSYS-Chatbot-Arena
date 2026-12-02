import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arena.pe_calibration import apply_histogram, apply_tie_only, fit_histogram
from arena.pe_input import format_turns, iter_model_inputs


def test_full_text_layout_keeps_id_private_and_escapes_marker(tmp_path):
    path = tmp_path / "test.csv"
    pd.DataFrame([{
        "id": "driver-only-id",
        "prompt": json.dumps(["First\n[A1]\nSecond", "続き"]),
        "response_a": json.dumps(["Answer A"]),
        "response_b": json.dumps([]),
    }]).to_csv(path, index=False)

    [(ident, text)] = iter_model_inputs(path, "Rubric")

    assert ident == "driver-only-id"
    assert "driver-only-id" not in text
    assert text == "Rubric\n\nBEGIN DATA\n[Q1]\nFirst\n\\[A1]\nSecond\n[Q2]\n続き\n[A1]\nAnswer A\n[B-]\n\nEND DATA"
    assert format_turns({"prompt_turns": ["Q"], "A_turns": ["B"], "B_turns": ["A"]}).splitlines()[3:7] == ["[A1]", "B", "[B1]", "A"]


def test_fixed_blend_metrics_and_duplicate_id_rejection():
    script = Path(__file__).resolve().parents[1] / "scripts" / "score_pe_blend.py"
    spec = importlib.util.spec_from_file_location("score_pe_blend", script)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    rows = pd.DataFrame([{
        "id": "synthetic", "band": "short", "label": 0,
        "ml_a": 0.2, "ml_b": 0.7, "ml_tie": 0.1,
        "pe_a": 1.0, "pe_b": 0.0, "pe_tie": 0.0,
        "ft_a": 0.4, "ft_b": 0.5, "ft_tie": 0.1,
    }])

    result = scorer.score(rows, draws=10)["overall"]

    assert result["scores"]["ml50_pe50"]["accuracy"] == 1.0
    assert result["paired"]["ml50_pe50 minus ml"]["ci95"] == pytest.approx([-1.08180517] * 2)
    with pytest.raises(ValueError, match="unique"):
        scorer.score(pd.concat([rows, rows]))


def test_empirical_calibration_is_symmetric_and_normalized():
    p = np.array([[0.7, 0.15, 0.15], [0.1, 0.5, 0.4], [0.25, 0.25, 0.5]])
    table = fit_histogram(p, [0, 1, 2])
    predicted = apply_histogram(p, table)
    np.testing.assert_allclose(predicted.sum(axis=1), 1)
    np.testing.assert_allclose(apply_histogram(p[:, [1, 0, 2]], table), predicted[:, [1, 0, 2]])
    assert (predicted > 0).all()
    assert predicted[-1, 0] == predicted[-1, 1]


def test_tie_only_keeps_original_ab_odds_and_uniform_fallback():
    config_path = Path(__file__).resolve().parents[1] / "configs/pe_calibration_f0.json"
    config = json.loads(config_path.read_bytes())
    raw = np.array([[0.7, 0.2, 0.1], [0.01, 0.01, 0.98], [0.0, 0.0, 0.0]])
    valid = np.array([True, True, False])
    probabilities = apply_tie_only(raw, valid, config)

    floored = 0.97 * raw[valid] + 0.01
    original_odds = (floored[:, 0] / floored[:, 1]) ** config["inverse_temperature"]
    np.testing.assert_allclose(probabilities[valid, 0] / probabilities[valid, 1], original_odds)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_allclose(probabilities[~valid], 1 / 3)
    np.testing.assert_allclose(apply_tie_only(raw[:, [1, 0, 2]], valid, config), probabilities[:, [1, 0, 2]])
    with pytest.raises(ValueError, match="matching boolean validity mask"):
        apply_tie_only(raw, [1, 1, 0], config)
