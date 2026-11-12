"""Train a prompt-grouped OOF LightGBM baseline on pairwise text features.

Calibration fitted and scored on this same OOF is exploratory. Use the nested
outer-holdout evaluation entry for a separate calibration comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arena.data import labels_from_one_hot, load_competition_data  # noqa: E402
from arena.calibration import (  # noqa: E402
    apply_temperature_and_prior_blend,
    fit_temperature_and_prior_blend,
)
from arena.metrics import (  # noqa: E402
    multiclass_accuracy,
    multiclass_log_loss,
    per_sample_log_loss,
)
from arena.submission import validate_submission  # noqa: E402
from arena.text_features import pair_features  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/fold_manifest.csv"),
    )
    parser.add_argument(
        "--oof-output",
        type=Path,
        default=Path("data/processed/oof_lgbm_features.csv"),
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=Path("reports/lgbm_feature_metrics.json"),
    )
    parser.add_argument(
        "--feature-cache",
        type=Path,
        default=Path("data/processed/pair_features.npz"),
    )
    parser.add_argument(
        "--submission-output",
        type=Path,
        default=Path("submissions/lgbm_features_calibrated.csv"),
    )
    parser.add_argument("--trees", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_lgbm_classifier(*, trees: int, seed: int) -> LGBMClassifier:
    """Build the historical baseline with its effective no-bagging settings."""

    return LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=trees,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=1.0,
        subsample_freq=0,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=4,
        verbosity=-1,
    )


def prepare_pair_features(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cache: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load a safe feature cache, rebuilding older object-array caches."""

    if feature_cache.exists():
        try:
            with np.load(feature_cache, allow_pickle=False) as cached:
                feature_names = cached["feature_names"].tolist()
                train_values = cached["train_features"]
                test_values = cached["test_features"]
                cached_train_ids = cached["train_ids"]
                cached_test_ids = cached["test_ids"]
        except ValueError as exc:
            if "Object arrays cannot be loaded when allow_pickle=False" not in str(exc):
                raise
            print("Rebuilding legacy feature cache with object-array metadata")
        else:
            current_train_ids = train["id"].astype(str).to_numpy()
            current_test_ids = test["id"].astype(str).to_numpy()
            if not np.array_equal(cached_train_ids.astype(str), current_train_ids):
                raise ValueError("Cached training features do not match training IDs")
            if not np.array_equal(cached_test_ids.astype(str), current_test_ids):
                raise ValueError("Cached test features do not match test IDs")
            return (
                pd.DataFrame(train_values, columns=feature_names),
                pd.DataFrame(test_values, columns=feature_names),
                feature_names,
            )

    features, feature_names = pair_features(
        train["prompt"],
        train["response_a"],
        train["response_b"],
    )
    test_features, test_feature_names = pair_features(
        test["prompt"],
        test["response_a"],
        test["response_b"],
    )
    if test_feature_names != feature_names:
        raise ValueError("Train and test feature schemas do not match")
    feature_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        feature_cache,
        train_features=features.to_numpy(dtype=np.float32),
        test_features=test_features.to_numpy(dtype=np.float32),
        feature_names=np.asarray(feature_names, dtype=str),
        train_ids=train["id"].astype(str).to_numpy(dtype=str),
        test_ids=test["id"].astype(str).to_numpy(dtype=str),
    )
    return features, test_features, feature_names


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    train, test, _ = load_competition_data(args.data_dir)
    labels = labels_from_one_hot(train)
    manifest = pd.read_csv(args.manifest)
    if manifest["id"].astype(str).tolist() != train["id"].astype(str).tolist():
        raise ValueError("Fold manifest row order does not match training data")
    folds = manifest["fold"].to_numpy(dtype=int)

    feature_started = time.perf_counter()
    features, test_features, feature_names = prepare_pair_features(
        train, test, args.feature_cache
    )
    feature_seconds = time.perf_counter() - feature_started
    print(
        f"Prepared {len(feature_names)} features in {feature_seconds:.1f}s "
        f"(cache: {args.feature_cache})"
    )

    oof = np.zeros((len(train), 3), dtype=float)
    fold_summaries: list[dict[str, object]] = []
    for fold_index in range(5):
        fold_started = time.perf_counter()
        fit_mask = folds != fold_index
        validation_mask = ~fit_mask
        model = build_lgbm_classifier(trees=args.trees, seed=args.seed)
        model.fit(features.loc[fit_mask], labels[fit_mask])
        probabilities = model.predict_proba(features.loc[validation_mask])
        ordered = np.zeros_like(probabilities)
        ordered[:, model.classes_.astype(int)] = probabilities
        oof[validation_mask] = ordered

        fold_loss = multiclass_log_loss(labels[validation_mask], ordered)
        fold_summary = {
            "fold": fold_index,
            "log_loss": fold_loss,
            "accuracy": multiclass_accuracy(labels[validation_mask], ordered),
            "seconds": time.perf_counter() - fold_started,
        }
        fold_summaries.append(fold_summary)
        print(
            f"Fold {fold_index}: log_loss={fold_loss:.6f}, "
            f"accuracy={fold_summary['accuracy']:.4f}, "
            f"time={fold_summary['seconds']:.1f}s"
        )

    prior_oof = np.zeros_like(oof)
    for fold_index in range(5):
        fit_mask = folds != fold_index
        validation_mask = ~fit_mask
        counts = np.bincount(labels[fit_mask], minlength=3)
        prior_oof[validation_mask] = counts / counts.sum()

    prior = np.bincount(labels, minlength=3) / len(labels)
    temperature, prior_weight = fit_temperature_and_prior_blend(
        oof,
        labels,
        prior,
    )
    calibrated_oof = apply_temperature_and_prior_blend(
        oof,
        temperature,
        prior_weight,
        prior,
    )

    full_model = build_lgbm_classifier(trees=args.trees, seed=args.seed).fit(
        features, labels
    )
    raw_test_probabilities = full_model.predict_proba(test_features)
    ordered_test = np.zeros_like(raw_test_probabilities)
    ordered_test[:, full_model.classes_.astype(int)] = raw_test_probabilities
    calibrated_test = apply_temperature_and_prior_blend(
        ordered_test,
        temperature,
        prior_weight,
        prior,
    )
    submission = pd.DataFrame(
        calibrated_test,
        columns=["winner_model_a", "winner_model_b", "winner_tie"],
    )
    submission.insert(0, "id", test["id"].to_numpy())
    validate_submission(submission, test["id"])
    args.submission_output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.submission_output, index=False)

    result = {
        "kind": "real_data_pairwise_feature_lgbm_baseline",
        "config": {
            "n_estimators": args.trees,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 50,
            "subsample": 1.0,
            "subsample_freq": 0,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "seed": args.seed,
            "validation": "prompt-grouped stratified 5-fold OOF",
        },
        "rows": int(len(train)),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "models": {
            "prior": {
                "log_loss": multiclass_log_loss(labels, prior_oof),
                "accuracy": multiclass_accuracy(labels, prior_oof),
            },
            "lgbm_features": {
                "log_loss": multiclass_log_loss(labels, oof),
                "accuracy": multiclass_accuracy(labels, oof),
            },
            "lgbm_features_calibrated": {
                "log_loss": multiclass_log_loss(labels, calibrated_oof),
                "accuracy": multiclass_accuracy(labels, calibrated_oof),
                "evaluation": "exploratory: calibration fitted and scored on the same OOF",
            },
        },
        "calibration": {
            "temperature": temperature,
            "prior_weight": prior_weight,
            "prior": prior.tolist(),
        },
        "fold_results": fold_summaries,
        "lgbm_minus_prior_row_loss": {
            "mean": float(
                (
                    per_sample_log_loss(labels, oof)
                    - per_sample_log_loss(labels, prior_oof)
                ).mean()
            )
        },
        "feature_seconds": feature_seconds,
        "total_seconds": time.perf_counter() - started,
    }

    args.oof_output.parent.mkdir(parents=True, exist_ok=True)
    output = pd.DataFrame(oof, columns=["winner_model_a", "winner_model_b", "winner_tie"])
    output.insert(0, "id", train["id"].to_numpy())
    output.to_csv(args.oof_output, index=False)

    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_output.write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )

    print()
    print(f"Prior OOF log loss: {result['models']['prior']['log_loss']:.6f}")
    print(
        "LightGBM feature OOF log loss: "
        f"{result['models']['lgbm_features']['log_loss']:.6f}"
    )
    print(f"LightGBM OOF accuracy: {result['models']['lgbm_features']['accuracy']:.4f}")
    print(
        "LightGBM calibrated OOF log loss (exploratory; same OOF fit and score): "
        f"{result['models']['lgbm_features_calibrated']['log_loss']:.6f}"
    )
    print(f"Wrote {args.oof_output}")
    print(f"Wrote {args.metrics_output}")
    print(f"Wrote {args.submission_output}")


if __name__ == "__main__":
    main()
