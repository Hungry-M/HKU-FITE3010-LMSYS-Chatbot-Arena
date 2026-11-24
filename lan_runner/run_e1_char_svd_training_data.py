"""Run the matched 55k and expanded training comparisons on the ML receiver."""

from __future__ import annotations

import argparse
from functools import partial
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
sys.path[:0] = [str(ROOT), str(RUNTIME), str(RUNTIME / "src")]

if __package__:
    from . import lan_ml_api as api
else:
    import lan_ml_api as api

TASK = "E1_CHAR_SVD_TRAINING_DATA"
SOURCE_WEIGHT_TASK = "E1_CHAR_SVD_SOURCE_WEIGHTS"
COMPOSITION_TASK = "E1_CHAR_SVD_SAMPLE_COMPOSITION"
SWAP_TASK = "E1_CHAR_SVD_SWAP_INFERENCE"
AUGMENTATION_TASK = "E1_CHAR_SVD_SWAP_TRAINING"
FOLLOWUP_TASKS = {"last_turn_matching": "E1_CHAR_SVD_LAST_TURN_MATCH", "two_stage": "E1_CHAR_SVD_TWO_STAGE"}
COUNT_SCRATCH_BYTES = 6 * 1024**3


def evaluate_on_target(train, records):
    extension = train.parent / "arena140k-v1" / "train-extension.csv"
    stage = "verify_extension"
    try:
        if api.sha256(extension) != records["extension_sha256"]:
            raise ValueError("extension_hash_mismatch")
        stage = "select_scratch"
        scratch = max((extension.parent, Path(os.environ["TEMP"])), key=lambda path: shutil.disk_usage(path).free)
        free = shutil.disk_usage(scratch).free
        if free < COUNT_SCRATCH_BYTES:
            return {"status": "failed", "stage": stage, "available_scratch_bytes": free,
                    "required_scratch_bytes": COUNT_SCRATCH_BYTES}
        stage = "run_comparison"
        os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
        from scripts.compare_e1_char_svd_training_data import evaluate

        options = {}
        if "composition_reference" in records:
            from scripts.compare_e1_char_svd_composition import evaluate_composition_split

            options["split_evaluator"] = partial(evaluate_composition_split, baseline=records["composition_reference"])
        elif "swap_reference" in records:
            from scripts.compare_e1_char_svd_swap import evaluate_swap_split

            options["split_evaluator"] = partial(evaluate_swap_split, baseline=records["swap_reference"],
                                                 augmentation_reference=records.get("augmentation_reference"),
                                                 followup=records.get("followup"))

        with TemporaryDirectory(prefix="fite3010-char-data-", dir=scratch) as folder:
            result = evaluate(train, extension, records, Path(folder), workers=8, **options)
        stage = "verify_snapshots_after_run"
        if api.sha256(train) != api.DATA_SHA256 or api.sha256(extension) != records["extension_sha256"]:
            raise ValueError("dataset_changed_during_training")
        return result
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        frame = error.__traceback__
        while frame.tb_next is not None:
            frame = frame.tb_next
        reason = str(error) if stage == "verify_extension" and isinstance(error, ValueError) else None
        return {"status": "failed", "stage": stage, "code": reason, "exception": type(error).__name__,
                "module": Path(frame.tb_frame.f_code.co_filename).name, "line": frame.tb_lineno,
                "winerror": getattr(error, "winerror", None), "errno": getattr(error, "errno", None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-machine-id", required=True)
    args = parser.parse_args()
    train = args.train_csv.resolve(strict=True)
    probe = api.preflight(ROOT, train)
    api.armed(probe, True, args.expected_machine_id)
    records = json.loads((RUNTIME / "char_svd_references.json").read_bytes())
    records["partition"] = RUNTIME / "time-assignments.npy"
    started = perf_counter()
    metrics = evaluate_on_target(train, records)
    if "composition_reference" in records:
        task = COMPOSITION_TASK
    elif "augmentation_reference" in records:
        task = AUGMENTATION_TASK
    elif "followup" in records:
        task = FOLLOWUP_TASKS[records["followup"]["method"]]
    elif "swap_reference" in records:
        task = SWAP_TASK
    else:
        task = SOURCE_WEIGHT_TASK if "source_weight_reference" in records else TASK
    report = {**probe, "task": task, "elapsed_seconds": perf_counter() - started,
              "runner_sha256": api.sha256(Path(__file__)), "development_metrics": metrics}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
