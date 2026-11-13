from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import isspmatrix_csr

from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS
from arena.development import make_development_split
from arena.field_tfidf import FieldTfidf
from arena.prompt_style import build_prompt_style, subset_masks
from arena.text_features import pair_features
from lan_runner.run_tfidf_char_ablation import CHAR_OPTIONS, compare
from scripts.prepare_data import sha256
from scripts.run_ml_confirmation import run_e8, summarize_e7
from scripts.run_ml_development import CONFIG_PATH, run_baseline

ROOT = Path(__file__).resolve().parents[1]


def synthetic_train() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "prompt": f'["Compare synthetic topic {group}"]' if label == 0
            else f"COMPARE  synthetic topic {group}",
            "response_a": ("clear choice", "weak choice", "similar answer")[label],
            "response_b": ("weak choice", "clear choice", "similar answer")[label],
            **{name: int(index == label) for index, name in enumerate(LABEL_COLUMNS)},
        }
        for group in range(90)
        for label in range(len(LABEL_COLUMNS))
    ])


def test_holdout_labels_do_not_affect_development_folds() -> None:
    train = synthetic_train()
    config = {
        "holdout_fraction": 0.2,
        "split_salt": "fite3010-ml-v1-20261112",
        "development_folds": 3,
        "seed": 42,
    }
    split = make_development_split(train, **config)
    assert split.holdout.any()
    train.loc[split.holdout, list(LABEL_COLUMNS)] = 0
    changed = make_development_split(train, **config)

    np.testing.assert_array_equal(split.holdout, changed.holdout)
    np.testing.assert_array_equal(split.folds, changed.folds)
    np.testing.assert_array_equal(split.labels, changed.labels)
    assert not (set(split.groups[split.holdout]) & set(split.groups[~split.holdout]))


def test_tfidf_shares_train_vocabulary_and_keeps_positions() -> None:
    train = pd.DataFrame({
        "prompt": ['["prompt token", "second turn"]'] * 4,
        "response_a": ['["alpha token"]'] * 4,
        "response_b": ['["bravo token"]'] * 4,
    })
    encoder = FieldTfidf()
    train_features = encoder.fit_transform(train)
    original_path = encoder.transform(train)
    np.testing.assert_array_equal(train_features.indptr, original_path.indptr)
    np.testing.assert_array_equal(train_features.indices, original_path.indices)
    np.testing.assert_allclose(train_features.data, original_path.data, rtol=1e-6)
    validation = pd.DataFrame({
        "prompt": ["validationonly"],
        "response_a": ["x " * 1600 + "bravo"],
        "response_b": ["alpha"],
    })
    features = encoder.transform(validation)
    vocabulary = encoder.vectorizer.vocabulary_
    width = len(vocabulary)

    assert "validationonly" not in vocabulary
    assert "second turn" in vocabulary
    assert isspmatrix_csr(features) and features.dtype == np.float32
    assert features.shape == (1, 3 * width)
    assert features[0, width + vocabulary["bravo"]] > 0
    assert features[0, 2 * width + vocabulary["alpha"]] > 0
    assert features[0, width + vocabulary["alpha"]] == 0


def test_character_ablation_only_appends_train_fitted_character_blocks(monkeypatch) -> None:
    from scripts import run_ml_development

    train = synthetic_train()
    validation = train.iloc[-3:].assign(response_a="zzzzzzzzzz")
    observed = []

    def record_score(model, fit_x, fit_y, validation_x, validation_y):
        assert model.C == 0.1 and model.random_state == 42
        assert isspmatrix_csr(fit_x) and isspmatrix_csr(validation_x)
        assert fit_x.dtype == validation_x.dtype == np.float32
        model.n_iter_ = np.array([1])
        observed.append((fit_x, validation_x))
        return {"log_loss": 1.05, "accuracy": 0.45, "model": model.get_params()}

    monkeypatch.setattr(run_ml_development, "fit_and_score", record_score)
    result = compare(
        train.iloc[:-3], validation, np.tile([0, 1, 2], 89), np.array([0, 1, 2]),
        seed=42, reference_loss=1.05,
    )
    baseline, expanded = observed
    word_width = baseline[0].shape[1]
    for word, combined in zip(baseline, expanded, strict=True):
        assert (word != combined[:, :word_width]).nnz == 0
    char_width = result["char_vocabulary_size"]
    assert expanded[0].shape[1] == word_width + 3 * char_width
    assert expanded[1][:, word_width + char_width:word_width + 2 * char_width].nnz == 0
    assert CHAR_OPTIONS == {"analyzer": "char", "ngram_range": (3, 5), "max_features": 20_000}
    assert result["log_loss_improvement"] == 0


def test_prompt_style_multiplies_only_the_matching_signed_differences() -> None:
    text = "Step 1: prepare\n- item\n\n~~~python\nprint(1)\n~~~"
    rows = pd.DataFrame({
        "prompt": ['["Answer briefly, step by step", "Write a Python function"]', "Why?"],
        "response_a": [text, text],
        "response_b": ["Plain answer.", "Plain answer."],
    })

    def measure(frame: pd.DataFrame):
        pair, _ = pair_features(*(frame[name] for name in PROMPT_COLUMNS))
        return pair, build_prompt_style(frame, pair)

    pair, style = measure(rows)
    np.testing.assert_array_equal(style.requirements.to_numpy(), [[1, 1, 1], [0, 0, 0]])
    np.testing.assert_allclose(style.interactions.iloc[0], [
        pair.loc[0, "log_char_ratio"], 1, 1, 1, 1, len("print(1)\n") / len(text),
    ])
    np.testing.assert_array_equal(style.interactions.iloc[1], np.zeros(6))
    swapped_rows = rows.assign(response_a=rows["response_b"], response_b=rows["response_a"])
    _, swapped = measure(swapped_rows)
    np.testing.assert_allclose(swapped.interactions, -style.interactions)

    masks = subset_masks(style, np.array([0, 2]), int(style.total_chars[0]))
    np.testing.assert_array_equal(masks["no_requirement"], [False, True])
    np.testing.assert_array_equal(masks["tie"], [False, True])
    np.testing.assert_array_equal(masks["multi_turn"], [True, False])
    np.testing.assert_array_equal(masks["long_text"], [True, False])
    np.testing.assert_array_equal(masks["contains_code"], [True, True])


def test_development_cli_audits_then_scores_the_same_f0(tmp_path: Path) -> None:
    train = synthetic_train()
    train_path = tmp_path / "synthetic_train.csv"
    train.to_csv(train_path, index=False)

    def run(stage: str) -> dict:
        completed = subprocess.run(
            [
                sys.executable, "-B", str(ROOT / "scripts" / "run_ml_development.py"),
                stage, "--train-csv", str(train_path),
            ],
            cwd=ROOT,
            capture_output=True,
            check=True,
            text=True,
        )
        assert "synthetic topic" not in completed.stdout
        return json.loads(completed.stdout)

    audit_report = run("audit")
    audit = audit_report["audit"]
    assert audit["passed"]
    assert audit["development_holdout_overlapping_prompt_groups"] == 0
    assert audit["development"]["rows"] + audit["final_holdout"]["rows"] == len(train)
    assert len(audit["folds"]) == 3
    assert all(fold["overlapping_prompt_groups"] == 0 for fold in audit["folds"])
    assert "development_metrics" not in audit_report
    f0 = audit["folds"][0]
    results = {}
    for stage in ("E0", "E1", "E2", "M2"):
        report = run(stage)
        assert report["protocol"] == audit_report["protocol"]
        assert report["input_sha256"] == audit_report["input_sha256"]
        assert "audit" not in report
        metrics = report["development_metrics"]
        assert metrics["fold"] == 0
        assert metrics["fit_rows"] == f0["fit"]["rows"]
        assert metrics["validation_rows"] == f0["validation"]["rows"]
        results[stage] = metrics

    assert np.isclose(results["E0"]["log_loss"], np.log(3))
    assert results["E1"]["feature_count"] == 80
    assert [item["model"]["C"] for item in results["E2"]["candidates"]] == [0.1, 1.0, 10.0]
    assert all(np.isfinite(item["log_loss"]) for item in results["E2"]["candidates"])
    m2 = results["M2"]["experiments"]
    assert list(m2) == ["E3", "E4", "E5", "E6a", "E6b"]
    e2_width = results["E2"]["feature_count"]
    assert [item["feature_count"] for item in m2.values()] == [
        e2_width + 84, e2_width + 87, e2_width + 93, 83, 89,
    ]
    for stage in ("E3", "E4", "E5"):
        assert m2[stage]["model"] == results["E2"]["candidates"][0]["model"]
    for stage in ("E6a", "E6b"):
        assert m2[stage]["model"] == results["E1"]["model"]
    for experiment in m2.values():
        assert experiment["subsets"]["no_requirement"]["rows"] == f0["validation"]["rows"]
        assert experiment["subsets"]["brief"] == {"rows": 0, "log_loss": None, "accuracy": None}
    assert list(tmp_path.iterdir()) == [train_path]


def test_ml_confirmation_replays_the_same_candidate_on_development_folds(tmp_path: Path) -> None:
    train_path = tmp_path / "synthetic_train.csv"
    train = synthetic_train().iloc[:-3]
    train.to_csv(train_path, index=False)
    protocol = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    split = make_development_split(train, **{
        name: protocol[name] for name in ("holdout_fraction", "split_salt", "development_folds", "seed")
    })
    metadata = {
        "protocol": protocol,
        "input_sha256": sha256(train_path),
        "class_order": list(LABEL_COLUMNS),
        "package_versions": {},
    }

    def report(stage: str, fold: int) -> dict:
        metrics = run_baseline(stage, train, split, fold=fold, seed=protocol["seed"])
        return {**metadata, "stage": stage, "development_metrics": metrics}

    m2 = report("M2", 0)
    for run in m2["development_metrics"]["experiments"].values():
        del run["subsets"]["decisive"]
    e7 = summarize_e7(m2, [report("E7", fold) for fold in range(3)])
    candidate = e7["calibration_candidate"]
    counts = [fold["validation_rows"] for fold in e7["folds"]]
    losses = [fold["experiments"][candidate]["log_loss"] for fold in e7["folds"]]
    assert e7["weighted"][candidate]["log_loss"] == np.average(losses, weights=counts)
    assert e7["weighted"][candidate]["rows"] == (~split.holdout).sum()
    assert e7["weighted"][candidate]["subsets"]["decisive"]["rows"] == (split.labels != 2).sum()

    e8 = run_e8(train_path, e7)
    assert e8["candidate"] == candidate
    assert e8["method"] == "temperature"
    assert e8["weighted"]["rows"] == sum(counts)
    assert np.isclose(e8["weighted"]["raw_log_loss"], e7["weighted"][candidate]["log_loss"])
    assert all("prior_weight" not in fold and fold["inner_splits"] == 3 for fold in e8["folds"])
