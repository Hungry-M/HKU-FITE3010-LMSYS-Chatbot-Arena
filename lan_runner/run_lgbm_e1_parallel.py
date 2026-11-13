"""Reproduce E1 F0 with the target's measured worker and thread counts."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
sys.path[:0] = [str(ROOT), str(RUNTIME / "src"), str(RUNTIME)]

import lan_ml_api as api  # noqa: E402


def run(train_csv: Path) -> dict:
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    import pandas as pd

    from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS
    from arena.development import make_development_split
    from scripts.run_ml_development import run_baseline

    protocol = json.loads((RUNTIME / "configs/ml_v1.json").read_bytes())
    train = pd.read_csv(train_csv, usecols=(*PROMPT_COLUMNS, *LABEL_COLUMNS))
    split = make_development_split(train, **{
        key: protocol[key] for key in ("holdout_fraction", "split_salt", "development_folds", "seed")
    })
    metrics = run_baseline(
        "E1", train, split, fold=protocol["screening_fold"], seed=protocol["seed"],
        feature_workers=8, model_threads=16,
    )
    if (metrics["fold"], metrics["fit_rows"], metrics["validation_rows"], metrics["feature_count"]) != (
        0, 30_483, 15_439, 80,
    ):
        raise api.RunnerError("unexpected_development_partition")
    delta = abs(metrics["log_loss"] - api.REFERENCE_LOSS)
    if not math.isfinite(delta) or delta > api.LOSS_TOLERANCE:
        raise api.RunnerError("e1_reference_not_reproduced")
    return {"protocol": protocol, **metrics, "absolute_reference_difference": delta}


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
    metrics = run(train_csv)
    if api.sha256(train_csv) != api.DATA_SHA256:
        raise api.RunnerError("dataset_changed_during_training")
    report = {
        **probe, "task": "E1_F0_PARALLEL", "runner_sha256": api.sha256(Path(__file__)),
        "elapsed_seconds": perf_counter() - started, "development_metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
