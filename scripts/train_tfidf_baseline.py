"""Train a prompt-grouped OOF TF-IDF baseline on the real competition data."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arena.data import labels_from_one_hot, load_competition_data  # noqa: E402
from arena.metrics import (  # noqa: E402
    multiclass_accuracy,
    multiclass_log_loss,
    per_sample_log_loss,
)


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
        default=Path("data/processed/oof_tfidf.csv"),
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=Path("reports/tfidf_baseline_metrics.json"),
    )
    parser.add_argument("--max-chars", type=int, default=3_000)
    parser.add_argument("--max-features", type=int, default=80_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def assemble_text(frame: pd.DataFrame, max_chars: int) -> pd.Series:
    """Build an ordered prompt/A/B representation for the lexical baseline."""

    def truncate(series: pd.Series) -> pd.Series:
        return series.fillna("").astype(str).str.slice(0, max_chars)

    prompt = truncate(frame["prompt"])
    response_a = truncate(frame["response_a"])
    response_b = truncate(frame["response_b"])
    return (
        "[PROMPT] "
        + prompt
        + " [RESPONSE_A] "
        + response_a
        + " [RESPONSE_B] "
        + response_b
    )


def ordered_probabilities(
    model: SGDClassifier,
    features: object,
) -> np.ndarray:
    raw = model.predict_proba(features)
    ordered = np.zeros((raw.shape[0], 3), dtype=float)
    ordered[:, model.classes_.astype(int)] = raw
    ordered = np.clip(ordered, 1e-12, 1.0)
    return ordered / ordered.sum(axis=1, keepdims=True)


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    train, _, _ = load_competition_data(args.data_dir)
    labels = labels_from_one_hot(train)

    manifest = pd.read_csv(args.manifest)
    if manifest["id"].astype(str).tolist() != train["id"].astype(str).tolist():
        raise ValueError("Fold manifest row order does not match training data")
    folds = manifest["fold"].to_numpy(dtype=int)
    if sorted(np.unique(folds).tolist()) != list(range(5)):
        raise ValueError("Expected folds 0 through 4")
    if not np.array_equal(manifest["label"].to_numpy(dtype=int), labels):
        raise ValueError("Fold manifest labels do not match training data")

    texts = assemble_text(train, args.max_chars)
    oof = np.zeros((len(train), 3), dtype=float)
    fold_summaries: list[dict[str, object]] = []

    for fold_index in range(5):
        fold_started = time.perf_counter()
        fit_mask = folds != fold_index
        validation_mask = ~fit_mask
        vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.95,
            max_features=args.max_features,
            sublinear_tf=True,
            strip_accents="unicode",
            dtype=np.float32,
        )
        train_features = vectorizer.fit_transform(texts[fit_mask])
        validation_features = vectorizer.transform(texts[validation_mask])
        model = SGDClassifier(
            loss="log_loss",
            alpha=1e-5,
            penalty="l2",
            max_iter=2_000,
            tol=1e-4,
            random_state=args.seed,
            average=True,
        )
        model.fit(train_features, labels[fit_mask])
        predictions = ordered_probabilities(model, validation_features)
        oof[validation_mask] = predictions

        fold_loss = multiclass_log_loss(labels[validation_mask], predictions)
        fold_summary = {
            "fold": fold_index,
            "train_rows": int(fit_mask.sum()),
            "validation_rows": int(validation_mask.sum()),
            "vocabulary_size": int(len(vectorizer.vocabulary_)),
            "log_loss": fold_loss,
            "accuracy": multiclass_accuracy(labels[validation_mask], predictions),
            "seconds": time.perf_counter() - fold_started,
        }
        fold_summaries.append(fold_summary)
        print(
            f"Fold {fold_index}: log_loss={fold_loss:.6f}, "
            f"accuracy={fold_summary['accuracy']:.4f}, "
            f"vocab={fold_summary['vocabulary_size']:,}, "
            f"time={fold_summary['seconds']:.1f}s"
        )

    prior_oof = np.zeros_like(oof)
    for fold_index in range(5):
        fit_mask = folds != fold_index
        validation_mask = ~fit_mask
        counts = np.bincount(labels[fit_mask], minlength=3)
        prior_oof[validation_mask] = counts / counts.sum()

    result = {
        "kind": "real_data_tfidf_baseline",
        "config": {
            "max_chars_per_field": args.max_chars,
            "max_features": args.max_features,
            "ngram_range": [1, 2],
            "min_df": 3,
            "classifier": "SGDClassifier(log_loss, average=True)",
            "alpha": 1e-5,
            "seed": args.seed,
            "validation": "prompt-grouped stratified 5-fold OOF",
        },
        "rows": int(len(train)),
        "models": {
            "prior": {
                "log_loss": multiclass_log_loss(labels, prior_oof),
                "accuracy": multiclass_accuracy(labels, prior_oof),
            },
            "tfidf": {
                "log_loss": multiclass_log_loss(labels, oof),
                "accuracy": multiclass_accuracy(labels, oof),
            },
        },
        "fold_results": fold_summaries,
        "tfidf_minus_prior_row_loss": {
            "mean": float(
                (
                    per_sample_log_loss(labels, oof)
                    - per_sample_log_loss(labels, prior_oof)
                ).mean()
            )
        },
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
    print(f"TF-IDF OOF log loss: {result['models']['tfidf']['log_loss']:.6f}")
    print(f"TF-IDF OOF accuracy: {result['models']['tfidf']['accuracy']:.4f}")
    print(f"Wrote {args.oof_output}")
    print(f"Wrote {args.metrics_output}")


if __name__ == "__main__":
    main()
