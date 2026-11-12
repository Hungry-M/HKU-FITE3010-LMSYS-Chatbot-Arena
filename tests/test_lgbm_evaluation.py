from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def test_lgbm_evaluation_cli_reports_only_aggregate_outer_metrics(tmp_path: Path) -> None:
    labels = np.tile([0, 1, 2], 60)
    rows = len(labels)
    train = pd.DataFrame(
        {
            "id": [f"synthetic-row-{index:03d}" for index in range(rows)],
            "prompt": np.repeat([f"Synthetic prompt {index}" for index in range(60)], 3),
            "response_a": [f"Answer A with {index % 5} words" for index in range(rows)],
            "response_b": [f"Answer B with {index % 7} words" for index in range(rows)],
            "winner_model_a": (labels == 0).astype(int),
            "winner_model_b": (labels == 1).astype(int),
            "winner_tie": (labels == 2).astype(int),
        }
    )
    train_csv = tmp_path / "synthetic_train.csv"
    metrics_json = tmp_path / "aggregate.json"
    train.to_csv(train_csv, index=False)

    repository_root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [
            sys.executable, "-B",
            str(repository_root / "scripts" / "evaluate_lgbm_calibration.py"),
            "--train-csv", str(train_csv),
            "--split-salt", "synthetic-locked-v1",
            "--inner-splits", "3",
            "--trees", "4",
            "--metrics-output", str(metrics_json),
        ],
        cwd=repository_root,
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(completed.stdout)
    assert result == json.loads(metrics_json.read_text(encoding="utf-8"))
    assert result["kind"] == "lgbm_group_holdout_nested_calibration"
    assert result["metrics"]["train_rows"] + result["metrics"]["validation_rows"] == rows
    assert result["metrics"]["inner_splits"] == 3
    assert np.isfinite(result["metrics"]["raw_log_loss"])
    assert np.isfinite(result["metrics"]["calibrated_log_loss"])
    assert "synthetic-row-" not in completed.stdout
    assert "Synthetic prompt" not in completed.stdout
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "aggregate.json", "synthetic_train.csv",
    ]
