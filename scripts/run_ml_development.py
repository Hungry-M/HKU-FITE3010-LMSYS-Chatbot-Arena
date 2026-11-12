"""Audit the locked ML split or score one baseline on development F0."""

from __future__ import annotations

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT_DIR = Path(__file__).resolve().parents[1]
for source_dir in (ROOT_DIR, ROOT_DIR / "src"):
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))

from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS  # noqa: E402
from arena.development import (  # noqa: E402
    DevelopmentSplit,
    audit_development_split,
    make_development_split,
)
from arena.field_tfidf import WORD_OPTIONS, FieldTfidf  # noqa: E402
from arena.metrics import multiclass_accuracy, multiclass_log_loss  # noqa: E402
from arena.text_features import pair_features  # noqa: E402
from scripts.prepare_data import sha256  # noqa: E402

CONFIG_PATH = ROOT_DIR / "configs" / "ml_v1.json"


def score(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    return {
        "log_loss": multiclass_log_loss(labels, probabilities),
        "accuracy": multiclass_accuracy(labels, probabilities),
    }


def fit_and_score(model, fit_x, fit_y, validation_x, validation_y) -> dict[str, object]:
    started = perf_counter()
    model.fit(fit_x, fit_y)
    fit_seconds = perf_counter() - started
    if not np.array_equal(model.classes_, np.arange(len(LABEL_COLUMNS))):
        raise ValueError("classifier probability columns do not match the locked label order")
    started = perf_counter()
    probabilities = model.predict_proba(validation_x)
    predict_seconds = perf_counter() - started
    return {
        **score(validation_y, probabilities),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "model": model.get_params(),
    }


def run_baseline(
    experiment: str,
    train: pd.DataFrame,
    split: DevelopmentSplit,
    *,
    fold: int,
    seed: int,
) -> dict[str, object]:
    validate = split.folds == fold
    fit_y, validation_y = split.labels[~validate], split.labels[validate]
    classes = set(range(len(LABEL_COLUMNS)))
    if set(fit_y) != classes or set(validation_y) != classes:
        raise ValueError("the development fit and validation partitions must contain all classes")

    result: dict[str, object] = {
        "fold": fold,
        "fit_rows": len(fit_y),
        "validation_rows": len(validation_y),
    }
    if experiment == "E0":
        priors = np.bincount(fit_y) / len(fit_y)
        predictions = np.broadcast_to(priors, (len(validation_y), len(priors)))
        return {
            **result,
            "class_priors": dict(zip(LABEL_COLUMNS, priors.tolist(), strict=True)),
            **score(validation_y, predictions),
        }

    development = train.iloc[~split.holdout]
    fit_rows = development.iloc[~validate]
    validation_rows = development.iloc[validate]
    started = perf_counter()
    if experiment == "E1":
        from scripts.train_lgbm_baseline import build_lgbm_classifier

        fit_x, feature_names = pair_features(*(fit_rows[name] for name in PROMPT_COLUMNS))
        validation_x, _ = pair_features(*(validation_rows[name] for name in PROMPT_COLUMNS))
        feature_seconds = perf_counter() - started
        model = build_lgbm_classifier(trees=500, seed=seed)
        return {
            **result,
            "feature_count": len(feature_names),
            "feature_seconds": feature_seconds,
            **fit_and_score(model, fit_x, fit_y, validation_x, validation_y),
        }

    encoder = FieldTfidf()
    fit_x = encoder.fit_transform(fit_rows)
    validation_x = encoder.transform(validation_rows)
    feature_seconds = perf_counter() - started
    candidates = []
    for c_value in (0.1, 1.0, 10.0):
        model = LogisticRegression(
            C=c_value, solver="saga", penalty="l2", max_iter=2_000, tol=1e-3,
            random_state=seed,
        )
        candidate = fit_and_score(model, fit_x, fit_y, validation_x, validation_y)
        iterations = int(model.n_iter_.max())
        candidates.append({
            **candidate,
            "iterations": iterations,
            "converged": iterations < model.max_iter,
        })
    return {
        **result,
        "tfidf": {**WORD_OPTIONS, "fields": list(PROMPT_COLUMNS), "dtype": "float32"},
        "vocabulary_size": len(encoder.vectorizer.vocabulary_),
        "feature_count": fit_x.shape[1],
        "feature_seconds": feature_seconds,
        "candidates": candidates,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "E0", "E1", "E2"))
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Optional path for the aggregate JSON")
    args = parser.parse_args()
    if args.output is not None and args.output.resolve() == args.train_csv.resolve():
        parser.error("--output must differ from --train-csv")

    protocol = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    split_config = {
        key: protocol[key] for key in ("holdout_fraction", "split_salt", "development_folds", "seed")
    }
    columns = ("prompt", *LABEL_COLUMNS) if args.stage in ("audit", "E0") else (
        *PROMPT_COLUMNS, *LABEL_COLUMNS
    )
    train = pd.read_csv(args.train_csv, usecols=columns)
    split = make_development_split(train, **split_config)
    packages = ["numpy", "pandas", "scikit-learn"]
    if args.stage == "E1":
        packages.append("lightgbm")
    elif args.stage == "E2":
        packages.append("scipy")
    report = {
        "stage": args.stage,
        "protocol": protocol,
        "input_sha256": sha256(args.train_csv),
        "class_order": list(LABEL_COLUMNS),
        "package_versions": {package: version(package) for package in packages},
    }

    if args.stage == "audit":
        audit = audit_development_split(train, split, development_folds=protocol["development_folds"])
        report["audit"] = audit
        exit_code = 0 if audit["passed"] else 1
    else:
        report["development_metrics"] = run_baseline(
            args.stage, train, split, fold=protocol["screening_fold"], seed=protocol["seed"],
        )
        exit_code = 0

    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
