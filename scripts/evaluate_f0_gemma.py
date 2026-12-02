"""Rebuild frozen E1 on F0 and compare it with saved Gemma probabilities."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / "src"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from arena.data import ID_COLUMN, LABEL_COLUMNS
from arena.gemma4_f0_plan import check_train_csv
from arena.llm_f0 import load_f0, score_f0_rows
from arena.metrics import multiclass_log_loss

SPLIT = ROOT / "configs/ml_v1.json"
E1_REFERENCE = 1.035162095949214
GEMMA_REFERENCE = 0.9345478911531568
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def score_predictions(validation, frame):
    score = score_f0_rows(validation, frame)
    aligned = frame.set_index(ID_COLUMN).loc[validation[ID_COLUMN], list(LABEL_COLUMNS)]
    return score, aligned.to_numpy(dtype=np.float64)


def compare(validation, e1, ab, ba):
    e1_loss, e1_p = score_predictions(validation, e1)
    ab_loss, ab_p = score_predictions(validation, ab)
    # B/A inference labels refer to swapped answer positions. Tie keeps its position.
    ba_aligned = ba.copy()
    first, second, _ = LABEL_COLUMNS
    ba_aligned[[first, second]] = ba[[second, first]].to_numpy()
    ba_loss, ba_p = score_predictions(validation, ba_aligned)
    labels = validation["label"].to_numpy()
    swap_p = (ab_p + ba_p) / 2
    swap_loss = multiclass_log_loss(labels, swap_p)
    if swap_loss < ab_loss:
        orientation, gemma_p = "swap_average", swap_p
    else:
        orientation, gemma_p = "original_ab", ab_p
    candidates = [
        {"e1_weight": weight, "gemma_weight": 1 - weight,
         "log_loss": multiclass_log_loss(labels, weight * e1_p + (1 - weight) * gemma_p)}
        for weight in WEIGHTS
    ]
    return {
        "validation_rows": len(validation),
        "e1_log_loss": e1_loss,
        "gemma_ab_log_loss": ab_loss,
        "gemma_ba_aligned_log_loss": ba_loss,
        "gemma_swap_average_log_loss": swap_loss,
        "blend_gemma_inputs": orientation,
        "blend": candidates,
        "f0_best": min(candidates, key=lambda result: result["log_loss"]),
    }


def rebuild_e1(training, validation, feature_workers, threads):
    from arena.parallel_text_features import extract_pair_features
    from scripts.train_lgbm_baseline import build_lgbm_classifier

    data = pd.concat((training, validation), ignore_index=True)
    features = extract_pair_features(data, workers=feature_workers)
    if features.shape[1] != 80:
        raise ValueError("Unexpected feature count for the frozen E1")
    model = build_lgbm_classifier(trees=500, seed=42).set_params(n_jobs=threads)
    model.fit(features.iloc[:len(training)], training["label"].to_numpy())
    if not np.array_equal(model.classes_, np.arange(len(LABEL_COLUMNS))):
        raise ValueError("E1 returned a different class order")
    predictions = pd.DataFrame(model.predict_proba(features.iloc[len(training):]), columns=LABEL_COLUMNS)
    predictions.insert(0, ID_COLUMN, validation[ID_COLUMN].to_numpy())
    return predictions


def require_reference(actual, expected, name, atol):
    if abs(actual - expected) > atol:
        raise ValueError(f"{name} F0 Log Loss {actual:.10f} did not reproduce {expected:.10f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("e1", "compare"))
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    check_train_csv(args.train_csv)
    training, validation = load_f0(args.train_csv, SPLIT)
    args.output.mkdir(parents=True, exist_ok=True)

    if args.stage == "e1":
        started = perf_counter()
        predictions = rebuild_e1(training, validation, args.feature_workers, args.threads)
        loss = score_f0_rows(validation, predictions)
        require_reference(loss, E1_REFERENCE, "Frozen E1", atol=1e-6)
        predictions.to_csv(args.output / "e1.csv", index=False)
        result = {"validation_rows": len(validation), "e1_log_loss": loss,
                  "e1_elapsed_seconds": perf_counter() - started}
        name = "e1-receipt.json"
    else:
        e1, ab, ba = [pd.read_csv(args.output / name) for name in ("e1.csv", "gemma_ab.csv", "gemma_ba.csv")]
        result = compare(validation, e1, ab, ba)
        require_reference(result["e1_log_loss"], E1_REFERENCE, "Frozen E1", atol=1e-6)
        require_reference(result["gemma_ab_log_loss"], GEMMA_REFERENCE, "Gemma adapter", atol=5e-5)
        name = "f0-inference-result.json"
    record = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (args.output / name).write_text(record, encoding="utf-8")
    print(record, end="", flush=True)


if __name__ == "__main__":
    main()
