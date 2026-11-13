"""Check one-pass TF-IDF against the previous F0 aggregate results."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from run_tfidf_char_ablation import MACHINE, api, run_comparison  # noqa: E402

REFERENCE = {
    "word_only": (1.0574454959682336, 0.4430986462853812, 20),
    "word_plus_char": (1.0503563205623716, 0.4519722779972796, 21),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    train_csv = args.train_csv.resolve(strict=True)
    probe = api.preflight(ROOT, train_csv)
    api.armed(probe, True, MACHINE)
    if args.output.exists():
        raise api.RunnerError("output_already_exists")

    started = perf_counter()
    result = run_comparison(train_csv, fold=0)
    deltas = {}
    for name, (loss, accuracy, iterations) in REFERENCE.items():
        observed = result[name]
        difference = abs(observed["log_loss"] - loss)
        deltas[name] = {
            "absolute_log_loss_difference": difference,
            "accuracy_difference": observed["accuracy"] - accuracy,
            "iteration_difference": observed["iterations"] - iterations,
            "matches_reference": bool(
                math.isfinite(difference) and difference <= api.LOSS_TOLERANCE
                and observed["accuracy"] == accuracy and observed["iterations"] == iterations
                and observed["converged"]
            ),
        }
    if api.sha256(train_csv) != api.DATA_SHA256:
        raise api.RunnerError("dataset_changed_during_training")
    report = {
        **probe, "task": "E2_F0_TFIDF_CPU_PROFILE", "runner_sha256": api.sha256(Path(__file__)),
        "elapsed_seconds": perf_counter() - started,
        "development_metrics": {**result, "reference_comparison": deltas},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
