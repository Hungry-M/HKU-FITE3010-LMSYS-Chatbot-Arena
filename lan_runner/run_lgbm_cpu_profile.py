"""Profile F0 feature workers and LightGBM threads on the signed ML runner."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
sys.path[:0] = [str(ROOT), str(RUNTIME / "src"), str(RUNTIME)]

import lan_ml_api as api  # noqa: E402


def profile(train_csv: Path) -> dict:
    # The estimator controls OpenMP. Limit BLAS and worker imports to one thread.
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    import pandas as pd

    from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS
    from arena.development import make_development_split
    from arena.parallel_text_features import extract_pair_features
    from scripts.run_ml_development import fit_and_score
    from scripts.train_lgbm_baseline import build_lgbm_classifier

    logical_cpus = os.cpu_count() or 1
    protocol = json.loads((RUNTIME / "configs/ml_v1.json").read_bytes())
    started = perf_counter()
    train = pd.read_csv(train_csv, usecols=(*PROMPT_COLUMNS, *LABEL_COLUMNS))
    split = make_development_split(train, **{
        key: protocol[key] for key in ("holdout_fraction", "split_salt", "development_folds", "seed")
    })
    development = train.iloc[~split.holdout]
    del train
    validate = split.folds == 0
    fit_y, validation_y = split.labels[~validate], split.labels[validate]
    if (len(fit_y), len(validation_y)) != (30_483, 15_439) or any(
        set(y) != {0, 1, 2} for y in (fit_y, validation_y)
    ):
        raise api.RunnerError("unexpected_development_partition")
    read_split_seconds = perf_counter() - started

    started = perf_counter()
    features = extract_pair_features(development)
    timings = [{"workers": 1, "seconds": perf_counter() - started, "exact_feature_match": True}]
    if features.shape != (len(development), 80):
        raise api.RunnerError("unexpected_feature_schema")
    for workers in (4, 8):
        if workers > logical_cpus:
            continue
        started = perf_counter()
        candidate = extract_pair_features(development, workers=workers)
        seconds = perf_counter() - started
        if not features.equals(candidate):
            raise api.RunnerError("parallel_features_differ_from_serial")
        timings.append({"workers": workers, "seconds": seconds, "exact_feature_match": True})
    fit_x, validation_x = features.iloc[~validate], features.iloc[validate]

    candidates = tuple(threads for threads in (4, 2, 8, 16) if threads <= logical_cpus)
    if 4 not in candidates:
        raise api.RunnerError("target_cpu_count_below_reference")
    runs = {threads: [] for threads in candidates}
    for threads in (*candidates, *reversed(candidates)):
        model = build_lgbm_classifier(trees=500, seed=protocol["seed"]).set_params(n_jobs=threads)
        result = fit_and_score(model, fit_x, fit_y, validation_x, validation_y)
        loss = result["log_loss"]
        if not math.isfinite(loss) or abs(loss - api.REFERENCE_LOSS) > api.LOSS_TOLERANCE:
            raise api.RunnerError("e1_reference_not_reproduced")
        runs[threads].append({
            key: result[key] for key in ("log_loss", "accuracy", "fit_seconds", "predict_seconds")
        })

    return {
        "protocol": protocol, "fold": 0, "fit_rows": len(fit_y),
        "validation_rows": len(validation_y), "feature_count": fit_x.shape[1],
        "logical_cpus": logical_cpus, "read_split_seconds": read_split_seconds,
        "reference_log_loss": api.REFERENCE_LOSS, "feature_timings": timings,
        "thread_timings": [
            {
                "threads": threads, "runs": repeats,
                "median_fit_seconds": median(run["fit_seconds"] for run in repeats),
                "median_fit_predict_seconds": median(
                    run["fit_seconds"] + run["predict_seconds"] for run in repeats
                ),
            }
            for threads, repeats in runs.items()
        ],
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
    if args.output.exists():
        raise api.RunnerError("output_already_exists")

    started = perf_counter()
    metrics = profile(train_csv)
    if api.sha256(train_csv) != api.DATA_SHA256:
        raise api.RunnerError("dataset_changed_during_training")
    report = {
        **probe, "task": "E1_F0_CPU_PROFILE", "runner_sha256": api.sha256(Path(__file__)),
        "elapsed_seconds": perf_counter() - started, "development_metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
