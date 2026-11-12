"""Combine E7 fold reports or evaluate temperature calibration on development folds."""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
for source_dir in (ROOT_DIR, ROOT_DIR / "src"):
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))

from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS  # noqa: E402
from arena.development import make_development_split  # noqa: E402
from arena.field_tfidf import FieldTfidf  # noqa: E402
from arena.prompt_style import build_prompt_style, subset_masks  # noqa: E402
from arena.text_features import pair_features  # noqa: E402
from arena.validation import evaluate_nested_calibration_split  # noqa: E402
from scripts.prepare_data import sha256  # noqa: E402
from scripts.run_ml_development import (  # noqa: E402
    CONFIG_PATH,
    E7_STAGES,
    build_development_logistic,
    linear_numeric_features,
    logistic_convergence,
    tree_features,
)
from scripts.train_lgbm_baseline import build_lgbm_classifier  # noqa: E402

METRICS = ("log_loss", "accuracy")
CALIBRATION_METRICS = ("raw_log_loss", "calibrated_log_loss", "raw_accuracy", "calibrated_accuracy")


def weighted_metrics(parts, metrics=METRICS, *, count_key="rows") -> dict:
    nonempty = [part for part in parts if part[count_key]]
    count = sum(part[count_key] for part in nonempty)
    return {
        "rows": count,
        **{
            name: (
                sum(part[count_key] * part[name] for part in nonempty) / count if count else None
            )
            for name in metrics
        },
    }


def comparison(reference, candidate, weights) -> dict:
    deltas = [a - b for a, b in zip(reference, candidate, strict=True)]
    return {
        "fold_log_loss_delta": deltas,
        "weighted_log_loss_delta": float(np.average(deltas, weights=weights)),
        "folds_improved": sum(delta > 0 for delta in deltas),
    }


def complete_f0_subsets(experiment: dict, rows: int) -> dict:
    subsets = experiment["subsets"]
    if "decisive" in subsets:
        return experiment
    tie = subsets["tie"]
    decisive_rows = rows - tie["rows"]
    decisive = {"rows": decisive_rows}
    for metric in METRICS:
        tie_total = tie["rows"] * tie[metric] if tie["rows"] else 0
        decisive[metric] = (rows * experiment[metric] - tie_total) / decisive_rows if decisive_rows else None
    return {**experiment, "subsets": {**subsets, "decisive": decisive}}


def summarize_e7(f0_m2: dict, fold_reports: list[dict]) -> dict:
    if len(fold_reports) != 3 or f0_m2["stage"] != "M2":
        raise ValueError("expected one M2 report and three E7 reports")
    metadata = {key: f0_m2[key] for key in ("protocol", "input_sha256", "class_order", "package_versions")}
    for fold, report in enumerate(fold_reports):
        if report["stage"] != "E7" or report["development_metrics"]["fold"] != fold:
            raise ValueError("expected E7 reports in F0, F1, F2 order")
        if any(report[key] != value for key, value in metadata.items()):
            raise ValueError("development reports use different input, protocol, or packages")
    previous_f0 = f0_m2["development_metrics"]
    folds = [report["development_metrics"].copy() for report in fold_reports]
    if any(previous_f0[key] != folds[0][key] for key in ("fold", "fit_rows", "validation_rows")):
        raise ValueError("M2 and E7 F0 have different boundaries")
    counts = [fold["validation_rows"] for fold in folds]
    if any(fold["fit_rows"] + fold["validation_rows"] != sum(counts) for fold in folds):
        raise ValueError("development row counts do not form a three-fold partition")
    folds[0]["experiments"] = {
        **folds[0]["experiments"],
        **{
            name: complete_f0_subsets(previous_f0["experiments"][name], counts[0])
            for name in E7_STAGES if name != "E1"
        },
    }

    weighted = {}
    for name in E7_STAGES:
        runs = [fold["experiments"][name] for fold in folds]
        if any(run["model"] != runs[0]["model"] for run in runs):
            raise ValueError(f"{name} parameters differ across development folds")
        weighted[name] = {
            **weighted_metrics({**run, "rows": n} for run, n in zip(runs, counts, strict=True)),
            "converged": all(run.get("converged", True) for run in runs),
            "subsets": {
                subset: weighted_metrics(run["subsets"][subset] for run in runs)
                for subset in runs[0]["subsets"]
            },
        }
    candidate = min(
        (name for name in E7_STAGES if weighted[name]["converged"]),
        key=lambda name: weighted[name]["log_loss"],
    )
    comparisons = {
        f"{new}_vs_{base}": comparison(
            [fold["experiments"][base]["log_loss"] for fold in folds],
            [fold["experiments"][new]["log_loss"] for fold in folds],
            counts,
        )
        for base, new in (("E4", "E5"), ("E1", "E6a"), ("E6a", "E6b"), ("E1", "E6b"))
    }
    return {
        **metadata, "stage": "E7", "folds": folds, "weighted": weighted,
        "comparisons": comparisons, "calibration_candidate": candidate,
    }


class StyleLogisticModel:
    """Fit vocabulary, IDF and numeric scaling inside each calibration fit."""

    def __init__(self, numeric_columns: list[str], seed: int) -> None:
        self.numeric_columns = numeric_columns
        self.encoder = FieldTfidf()
        self.scaler = StandardScaler(with_mean=False)
        self.model = build_development_logistic(0.1, seed)

    @property
    def classes_(self) -> np.ndarray:
        return self.model.classes_

    def fit(self, features: pd.DataFrame, labels: np.ndarray) -> StyleLogisticModel:
        words = self.encoder.fit_transform(features)
        numeric = self.scaler.fit_transform(features[self.numeric_columns])
        self.model.fit(hstack([words, csr_matrix(numeric)], format="csr"), labels)
        if not logistic_convergence(self.model)["converged"]:
            raise RuntimeError("the logistic calibration model hit its iteration limit")
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        words = self.encoder.transform(features)
        numeric = self.scaler.transform(features[self.numeric_columns])
        return self.model.predict_proba(hstack([words, csr_matrix(numeric)], format="csr"))


def run_e8(train_csv: Path, e7: dict) -> dict:
    protocol = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if (
        e7["stage"] != "E7" or protocol != e7["protocol"]
        or sha256(train_csv) != e7["input_sha256"] or list(LABEL_COLUMNS) != e7["class_order"]
    ):
        raise ValueError("E8 must use the same input and protocol as E7")
    if any(version(package) != expected for package, expected in e7["package_versions"].items()):
        raise ValueError("E8 must use the same package versions as E7")
    train = pd.read_csv(train_csv, usecols=(*PROMPT_COLUMNS, *LABEL_COLUMNS))
    split = make_development_split(train, **{
        key: protocol[key] for key in ("holdout_fraction", "split_salt", "development_folds", "seed")
    })
    development = train.iloc[~split.holdout].reset_index(drop=True)
    groups = split.groups[~split.holdout]
    del train
    pair, _ = pair_features(*(development[name] for name in PROMPT_COLUMNS))
    style = build_prompt_style(development, pair)
    candidate = e7["calibration_candidate"]
    seed = protocol["seed"]
    if candidate in ("E4", "E5"):
        numeric = linear_numeric_features(pair, style, candidate)
        features = pd.concat([development[list(PROMPT_COLUMNS)], numeric], axis=1)
        model_factory = partial(StyleLogisticModel, numeric.columns.tolist(), seed)
    elif candidate in ("E1", "E6a", "E6b"):
        features = tree_features(pair, style, candidate)
        model_factory = partial(build_lgbm_classifier, trees=500, seed=seed)
    else:
        raise ValueError("unknown E7 candidate")

    folds = []
    for fold, previous in enumerate(e7["folds"]):
        started = perf_counter()
        validation = split.folds == fold
        train_indices = np.flatnonzero(~validation)
        validation_indices = np.flatnonzero(validation)
        if previous["fit_rows"] != len(train_indices) or previous["validation_rows"] != len(validation_indices):
            raise ValueError("E7 and E8 have different fold sizes")
        cutoff = int(np.quantile(style.total_chars[train_indices], 0.90, method="higher"))
        metrics = evaluate_nested_calibration_split(
            features, split.labels, groups, train_indices, validation_indices, model_factory,
            inner_splits=3, seed=seed, calibration="temperature",
            validation_subsets={
                name: mask[validation] for name, mask in subset_masks(style, split.labels, cutoff).items()
            },
        )
        expected = previous["experiments"][candidate]["log_loss"]
        if not np.isclose(metrics["raw_log_loss"], expected, rtol=0, atol=1e-8):
            raise ValueError(f"E8 F{fold} raw score does not reproduce the E7 candidate")
        folds.append({"fold": fold, "elapsed_seconds": perf_counter() - started, **metrics})
        print(f"E8 F{fold} complete", file=sys.stderr, flush=True)
    weighted = weighted_metrics(folds, CALIBRATION_METRICS, count_key="validation_rows")
    weighted["subsets"] = {
        name: weighted_metrics((fold["subsets"][name] for fold in folds), CALIBRATION_METRICS)
        for name in folds[0]["subsets"]
    }
    return {
        **{key: e7[key] for key in ("protocol", "input_sha256", "class_order", "package_versions")},
        "stage": "E8", "candidate": candidate, "method": "temperature",
        "folds": folds, "weighted": weighted,
        "comparison": comparison(
            [fold["raw_log_loss"] for fold in folds],
            [fold["calibrated_log_loss"] for fold in folds],
            [fold["validation_rows"] for fold in folds],
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("E7", "E8"))
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--train-csv", type=Path, help="Required for E8")
    args = parser.parse_args()
    if (args.stage == "E8") != (args.train_csv is not None):
        parser.error("--train-csv is required for E8 and only applies to E8")

    def load(name: str) -> dict:
        return json.loads((args.reports_dir / name).read_text(encoding="utf-8"))

    if args.stage == "E7":
        report = summarize_e7(load("f0_m2.json"), [load(f"f{i}_e7.json") for i in range(3)])
    else:
        report = run_e8(args.train_csv, load("e7_summary.json"))
    output = args.reports_dir / f"{args.stage.lower()}_summary.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved aggregate metrics to {output}")


if __name__ == "__main__":
    main()
