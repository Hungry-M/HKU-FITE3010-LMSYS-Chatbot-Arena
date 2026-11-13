"""Compare word and word-plus-character TF-IDF on the target's locked F0."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
if __package__:
    from . import lan_ml_api as api
else:
    sys.path.insert(0, str(ROOT))
    import lan_ml_api as api

MACHINE = "9e26916a1df4b1d7f05df00de603507f52dfbe84cf6a09e9c2c7ab42dccd5bbc"
TASK = "E2_F0_CHAR_TFIDF_ABLATION"
REFERENCE_LOSS = 1.0574454959682336
CHAR_OPTIONS = {"analyzer": "char", "ngram_range": (3, 5), "max_features": 20_000}


def compare(fit_rows, validation_rows, fit_y, validation_y, *, seed, reference_loss):
    import numpy as np
    from scipy.sparse import hstack

    from arena.field_tfidf import WORD_OPTIONS, FieldTfidf
    from scripts.run_ml_development import (
        build_development_logistic, fit_and_score, logistic_convergence,
    )

    def score(fit_x, validation_x):
        if fit_x.dtype != np.float32 or validation_x.dtype != np.float32:
            raise api.RunnerError("unexpected_feature_dtype")
        model = build_development_logistic(0.1, seed)
        metrics = fit_and_score(model, fit_x, fit_y, validation_x, validation_y)
        return {**metrics, **logistic_convergence(model), "feature_count": fit_x.shape[1]}

    started = perf_counter()
    word = FieldTfidf()
    fit_x = word.fit_transform(fit_rows)
    validation_x = word.transform(validation_rows)
    word_vocab_size = len(word.vectorizer.vocabulary_)
    word_feature_seconds = perf_counter() - started
    baseline = score(fit_x, validation_x)
    reference_difference = abs(baseline["log_loss"] - reference_loss)
    if not baseline["converged"] or not math.isfinite(reference_difference) or reference_difference > api.LOSS_TOLERANCE:
        raise api.RunnerError("e2_word_reference_not_reproduced")

    started = perf_counter()
    char = FieldTfidf()
    char.vectorizer.set_params(**CHAR_OPTIONS)
    fit_x = hstack([fit_x, char.fit_transform(fit_rows)], format="csr", dtype=np.float32)
    validation_x = hstack([validation_x, char.transform(validation_rows)], format="csr", dtype=np.float32)
    char_feature_seconds = perf_counter() - started
    candidate = score(fit_x, validation_x)
    return {
        "word_only": baseline,
        "word_plus_char": candidate,
        "word_options": WORD_OPTIONS,
        "char_options": {**WORD_OPTIONS, **CHAR_OPTIONS},
        "word_vocabulary_size": word_vocab_size,
        "char_vocabulary_size": len(char.vectorizer.vocabulary_),
        "word_feature_seconds": word_feature_seconds,
        "additional_char_feature_seconds": char_feature_seconds,
        "absolute_word_reference_difference": reference_difference,
        "log_loss_improvement": baseline["log_loss"] - candidate["log_loss"],
        "accuracy_change": candidate["accuracy"] - baseline["accuracy"],
    }


def run_comparison(train_csv: Path) -> dict:
    runtime = ROOT / "runtime"
    sys.path[:0] = [str(runtime / "src"), str(runtime)]
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"

    import pandas as pd

    from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS
    from arena.development import make_development_split

    protocol = json.loads((runtime / "configs" / "ml_v1.json").read_bytes())
    train = pd.read_csv(train_csv, usecols=(*PROMPT_COLUMNS, *LABEL_COLUMNS))
    split = make_development_split(train, **{
        key: protocol[key] for key in ("holdout_fraction", "split_salt", "development_folds", "seed")
    })
    fold = protocol["screening_fold"]
    validate = split.folds == fold
    fit_y, validation_y = split.labels[~validate], split.labels[validate]
    if (fold, len(fit_y), len(validation_y)) != (0, 30483, 15439) or any(
        set(labels) != {0, 1, 2} for labels in (fit_y, validation_y)
    ):
        raise api.RunnerError("unexpected_development_partition")
    development = train.iloc[~split.holdout]
    del train
    return {
        "protocol": protocol, "fold": fold, "fit_rows": len(fit_y), "validation_rows": len(validation_y),
        **compare(
            development.iloc[~validate], development.iloc[validate], fit_y, validation_y,
            seed=protocol["seed"], reference_loss=REFERENCE_LOSS,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    identity = api.host_info()
    if not identity["hardware_match"] or identity["machine_id"] != MACHINE:
        raise api.RunnerError("wrong_target_machine")
    if args.output.suffix.lower() != ".json" or args.output.exists():
        raise api.RunnerError("output_must_be_a_new_json_file")
    train_csv = args.train_csv.resolve(strict=True)
    probe = api.preflight(ROOT, train_csv)
    api.armed(probe, True, MACHINE)
    started = perf_counter()
    metrics = run_comparison(train_csv)
    if api.sha256(train_csv) != api.DATA_SHA256:
        raise api.RunnerError("dataset_changed_during_training")
    result = {
        **probe, "task": TASK, "runner_sha256": api.sha256(Path(__file__)),
        "elapsed_seconds": perf_counter() - started, "development_metrics": metrics,
    }
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print("Saved aggregate F0 character ablation report.")


if __name__ == "__main__":
    try:
        main()
    except api.RunnerError as error:
        sys.exit(f"F0 character ablation: {error}")
    except (KeyError, OSError, ValueError):
        sys.exit("F0 character ablation: input_or_output_failed")
