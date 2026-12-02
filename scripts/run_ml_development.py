"""Audit the locked ML split or run experiments on development folds."""

from __future__ import annotations

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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
from arena.parallel_text_features import extract_pair_features  # noqa: E402
from arena.prompt_style import build_prompt_style, subset_masks  # noqa: E402
from arena.text_features import pair_features  # noqa: E402
from scripts.prepare_data import sha256  # noqa: E402

CONFIG_PATH = ROOT_DIR / "configs" / "ml_v1.json"
M2_STAGES = ("E3", "E4", "E5", "E6a", "E6b")
E7_STAGES = ("E1", "E4", "E5", "E6a", "E6b")


def score(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    return {
        "log_loss": multiclass_log_loss(labels, probabilities),
        "accuracy": multiclass_accuracy(labels, probabilities),
    }


def fit_and_score(
    model, fit_x, fit_y, validation_x, validation_y, *, subsets=None, return_probabilities=False,
    sample_weight=None,
) -> dict[str, object]:
    started = perf_counter()
    fit_options = {} if sample_weight is None else {"sample_weight": sample_weight}
    model.fit(fit_x, fit_y, **fit_options)
    fit_seconds = perf_counter() - started
    if not np.array_equal(model.classes_, np.arange(len(LABEL_COLUMNS))):
        raise ValueError("classifier probability columns do not match the locked label order")
    started = perf_counter()
    probabilities = model.predict_proba(validation_x)
    predict_seconds = perf_counter() - started
    result = {
        **score(validation_y, probabilities),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "model": model.get_params(),
    }
    if subsets is not None:
        result["subsets"] = {
            name: {
                "rows": int(mask.sum()),
                **(score(validation_y[mask], probabilities[mask])
                   if mask.any() else {"log_loss": None, "accuracy": None}),
            }
            for name, mask in subsets.items()
        }
    if return_probabilities:
        return result, probabilities
    return result


def build_development_logistic(c_value: float, seed: int) -> LogisticRegression:
    return LogisticRegression(
        C=c_value, solver="saga", penalty="l2", max_iter=2_000, tol=1e-3,
        random_state=seed,
    )


def logistic_convergence(model: LogisticRegression) -> dict[str, int | bool]:
    iterations = int(model.n_iter_.max())
    return {"iterations": iterations, "converged": iterations < model.max_iter}


def tree_features(pair, style, stage: str) -> pd.DataFrame:
    if stage == "E1":
        return pair
    blocks = [pair, style.requirements]
    if stage == "E6b":
        blocks.append(style.interactions)
    return pd.concat(blocks, axis=1)


def linear_numeric_features(pair, style, stage: str) -> pd.DataFrame:
    blocks = [pair, style.extra_differences]
    if stage in ("E4", "E5"):
        blocks.append(style.requirements)
    if stage == "E5":
        blocks.append(style.interactions)
    return pd.concat(blocks, axis=1)


def run_prompt_style_ablations(
    fit_rows: pd.DataFrame,
    fit_y: np.ndarray,
    validation_rows: pd.DataFrame,
    validation_y: np.ndarray,
    *,
    seed: int,
    stages: tuple[str, ...] = M2_STAGES,
) -> dict[str, object]:
    from scripts.train_lgbm_baseline import build_lgbm_classifier

    fit_pair, _ = pair_features(*(fit_rows[name] for name in PROMPT_COLUMNS))
    fit_style = build_prompt_style(fit_rows, fit_pair)
    long_text_chars = int(np.quantile(fit_style.total_chars, 0.90, method="higher"))
    coverage = {
        name: {"rows": int(flag.sum()), "fraction": float(flag.mean())}
        for name, flag in fit_style.requirements.items()
    }
    print(
        json.dumps({"fit_requirement_coverage": coverage, "long_text_chars": long_text_chars}),
        file=sys.stderr, flush=True,
    )

    validation_pair, _ = pair_features(*(validation_rows[name] for name in PROMPT_COLUMNS))
    validation_style = build_prompt_style(validation_rows, validation_pair)
    subsets = subset_masks(validation_style, validation_y, long_text_chars)
    linear_stages = tuple(stage for stage in stages if stage in ("E3", "E4", "E5"))

    experiments = {}
    if linear_stages:
        encoder = FieldTfidf()
        fit_text = encoder.fit_transform(fit_rows)
        validation_text = encoder.transform(validation_rows)
        for stage in linear_stages:
            scaler = StandardScaler(with_mean=False)
            fit_scaled = scaler.fit_transform(linear_numeric_features(fit_pair, fit_style, stage))
            validation_scaled = scaler.transform(
                linear_numeric_features(validation_pair, validation_style, stage)
            )
            model = build_development_logistic(0.1, seed)
            result = fit_and_score(
                model,
                hstack([fit_text, csr_matrix(fit_scaled)], format="csr"),
                fit_y,
                hstack([validation_text, csr_matrix(validation_scaled)], format="csr"),
                validation_y, subsets=subsets,
            )
            experiments[stage] = {
                **result, **logistic_convergence(model),
                "feature_count": fit_text.shape[1] + fit_scaled.shape[1],
            }
            print(f"{stage} complete", file=sys.stderr, flush=True)
        del fit_text, validation_text

    for stage in stages:
        if stage in linear_stages:
            continue
        fit_x = tree_features(fit_pair, fit_style, stage)
        validation_x = tree_features(validation_pair, validation_style, stage)
        model = build_lgbm_classifier(trees=500, seed=seed)
        experiments[stage] = {
            **fit_and_score(model, fit_x, fit_y, validation_x, validation_y, subsets=subsets),
            "feature_count": fit_x.shape[1],
        }
        print(f"{stage} complete", file=sys.stderr, flush=True)

    return {
        "fit_requirement_coverage": coverage,
        "long_text_chars": long_text_chars,
        "experiments": experiments,
    }


def run_baseline(
    experiment: str,
    train: pd.DataFrame,
    split: DevelopmentSplit,
    *,
    fold: int,
    seed: int,
    feature_workers: int = 1,
    model_threads: int = 4,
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
    if experiment in ("M2", "E7"):
        stages = M2_STAGES if experiment == "M2" else E7_STAGES if fold else ("E1",)
        return {
            **result,
            **run_prompt_style_ablations(
                fit_rows, fit_y, validation_rows, validation_y, seed=seed, stages=stages,
            ),
        }

    started = perf_counter()
    if experiment == "E1":
        from scripts.train_lgbm_baseline import build_lgbm_classifier

        features = extract_pair_features(development, workers=feature_workers)
        feature_seconds = perf_counter() - started
        model = build_lgbm_classifier(trees=500, seed=seed).set_params(n_jobs=model_threads)
        return {
            **result,
            "feature_count": features.shape[1],
            "feature_workers": feature_workers,
            "feature_seconds": feature_seconds,
            **fit_and_score(model, features.iloc[~validate], fit_y, features.iloc[validate], validation_y),
        }

    encoder = FieldTfidf()
    fit_x = encoder.fit_transform(fit_rows)
    validation_x = encoder.transform(validation_rows)
    feature_seconds = perf_counter() - started
    candidates = []
    for c_value in (0.1, 1.0, 10.0):
        model = build_development_logistic(c_value, seed)
        candidate = fit_and_score(model, fit_x, fit_y, validation_x, validation_y)
        candidates.append({**candidate, **logistic_convergence(model)})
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
    parser.add_argument("stage", choices=("audit", "E0", "E1", "E2", "M2", "E7"))
    parser.add_argument("--fold", type=int, choices=(0, 1, 2), help="Required for E7")
    parser.add_argument("--feature-workers", type=int, help="E1 pair-feature processes (default: 1)")
    parser.add_argument("--model-threads", type=int, help="E1 LightGBM threads (default: 4)")
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Optional path for the aggregate JSON")
    args = parser.parse_args()
    if (args.stage == "E7") != (args.fold is not None):
        parser.error("--fold is required for E7 and only applies to E7")
    for value in (args.feature_workers, args.model_threads):
        if value is not None and (args.stage != "E1" or value < 1):
            parser.error("worker and thread counts must be positive and only apply to E1")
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
    if args.stage in ("E1", "M2", "E7"):
        packages.append("lightgbm")
    if args.stage in ("E2", "M2", "E7"):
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
            args.stage, train, split,
            fold=protocol["screening_fold"] if args.fold is None else args.fold,
            seed=protocol["seed"],
            feature_workers=args.feature_workers or 1,
            model_threads=args.model_threads or 4,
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
