from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import isspmatrix_csr

from arena.data import LABEL_COLUMNS
from arena.development import make_development_split
from arena.field_tfidf import FieldTfidf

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
    encoder.fit_transform(train)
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
    for stage in ("E0", "E1", "E2"):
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
    assert list(tmp_path.iterdir()) == [train_path]
