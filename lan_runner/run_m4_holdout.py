"""Score the frozen E1 once on the locked final holdout and save aggregates."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
FREEZE = RUNTIME / "configs/ml_v1_m4.json"
sys.path[:0] = [str(ROOT), str(RUNTIME / "src"), str(RUNTIME)]

import lan_ml_api as api  # noqa: E402


def evaluate(train_csv: Path, freeze: dict) -> dict:
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    import pandas as pd

    from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS, labels_from_one_hot, prompt_groups
    from arena.parallel_text_features import extract_pair_features
    from arena.splits import make_hash_group_holdout
    from scripts.run_ml_development import fit_and_score
    from scripts.train_lgbm_baseline import build_lgbm_classifier

    split = freeze["split"]
    if freeze["class_order"] != list(LABEL_COLUMNS) or split["method"] != "sha256_canonical_prompt_group":
        raise api.RunnerError("unexpected_frozen_protocol")
    train = pd.read_csv(train_csv, usecols=(*PROMPT_COLUMNS, *LABEL_COLUMNS))
    groups = prompt_groups(train["prompt"])
    holdout = make_hash_group_holdout(groups, fraction=split["holdout_fraction"], salt=split["split_salt"])
    fit_rows, holdout_rows = int((~holdout).sum()), int(holdout.sum())
    overlapping_groups = len(set(groups[~holdout]) & set(groups[holdout]))
    if (fit_rows, holdout_rows) != (split["fit_rows"], split["holdout_rows"]) or overlapping_groups:
        raise api.RunnerError("unexpected_final_holdout_partition")
    labels = labels_from_one_hot(train)
    if any(set(labels[mask]) != {0, 1, 2} for mask in (~holdout, holdout)):
        raise api.RunnerError("final_partition_missing_class")

    workers = freeze["runtime"]["target_feature_workers"]
    threads = freeze["runtime"]["target_model_threads"]
    params = freeze["model"]
    model = build_lgbm_classifier(trees=params["n_estimators"], seed=params["random_state"])
    model.set_params(n_jobs=threads)
    actual = model.get_params()
    if any(actual.get(name) != value for name, value in params.items()):
        raise api.RunnerError("frozen_model_params_do_not_match_e1")

    started = perf_counter()
    features = extract_pair_features(train, workers=workers)
    feature_seconds = perf_counter() - started
    if features.shape != (len(train), freeze["feature_count"]):
        raise api.RunnerError("unexpected_frozen_feature_count")
    result = fit_and_score(model, features.iloc[~holdout], labels[~holdout],
                           features.iloc[holdout], labels[holdout])
    return {
        "evaluation_scope": "locked_final_holdout",
        "freeze_id": freeze["freeze_id"], "freeze_sha256": api.sha256(FREEZE),
        "fit_rows": fit_rows, "holdout_rows": holdout_rows,
        "overlapping_prompt_groups": overlapping_groups, "feature_count": features.shape[1],
        "feature_seconds": feature_seconds, "fit_seconds": result["fit_seconds"],
        "predict_seconds": result["predict_seconds"],
        **{name: result[name] for name in freeze["metrics"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--expected-machine-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    train_csv = args.train_csv.resolve(strict=True)
    probe = api.preflight(ROOT, train_csv)
    api.armed(probe, True, args.expected_machine_id)
    freeze = json.loads(FREEZE.read_bytes())
    if (freeze["data_sha256"] != probe["dataset_sha256"] or freeze["selection"] != "E1"
            or freeze["calibration"] != "none" or freeze["llm"] or freeze["blend"]):
        raise api.RunnerError("unexpected_m4_freeze")
    if args.output.exists():
        raise api.RunnerError("output_already_exists")

    started = perf_counter()
    metrics = evaluate(train_csv, freeze)
    if api.sha256(train_csv) != freeze["data_sha256"]:
        raise api.RunnerError("dataset_changed_during_training")
    report = {
        **probe, "task": "M4_E1_FINAL_HOLDOUT", "runner_sha256": api.sha256(Path(__file__)),
        "elapsed_seconds": perf_counter() - started, "development_metrics": metrics,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
