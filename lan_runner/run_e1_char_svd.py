"""Run the fixed expanded E1 character ablation on the signed ML receiver."""

from __future__ import annotations

import argparse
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

TASK = "E1_EXTENDED_CHAR_SVD_ABLATION"
# The measured 579,703,254-entry count matrix and one same-sized float32/int32
# training copy total at most 9,275,252,064 bytes. Keep a further 1 GiB free.
SCRATCH_BYTES = 2 * 579_703_254 * 8 + 1024**3


def evaluate_on_target(train: Path, records: dict) -> dict:
    extension = train.parent / "arena140k-v1" / "train-extension.csv"
    stage = "verify_extension"
    try:
        if api.sha256(extension) != records["extension_sha256"]:
            raise api.RunnerError("extension_hash_mismatch")
        # A Windows file mapping can hold both sparse matrices on disk while
        # the fit only needs small dense blocks in memory.
        stage = "select_scratch"
        candidates = (extension.parent, Path(os.environ["TEMP"]))
        scratch_root = max(candidates, key=lambda path: shutil.disk_usage(path).free)
        free = shutil.disk_usage(scratch_root).free
        if free < SCRATCH_BYTES:
            return {"status": "failed", "stage": stage, "available_scratch_bytes": free,
                    "required_scratch_bytes": SCRATCH_BYTES}
        stage = "load_experiment"
        from scripts.compare_e1_char_svd import evaluate

        stage = "run_experiment"
        with TemporaryDirectory(prefix="fite3010-char-svd-", dir=scratch_root) as temp:
            # Independent subprocesses exchange bounded shard files instead of
            # the named pipes that ProcessPoolExecutor requires on Windows.
            metrics = evaluate(train, extension, records, Path(temp), workers=8, math_threads=4, independent=True)
        stage = "verify_snapshots_after_run"
        if api.sha256(train) != api.DATA_SHA256 or api.sha256(extension) != records["extension_sha256"]:
            raise api.RunnerError("dataset_changed_during_training")
        return {"status": "complete", **metrics}
    except Exception as error:
        frame = error.__traceback__
        while frame.tb_next is not None:
            frame = frame.tb_next
        # Report only the failure type and code location, never a data row or full path.
        return {"status": "failed", "stage": stage, "exception": type(error).__name__,
                "module": Path(frame.tb_frame.f_code.co_filename).name, "line": frame.tb_lineno,
                "winerror": getattr(error, "winerror", None), "errno": getattr(error, "errno", None)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-machine-id", required=True)
    args = parser.parse_args()
    train = args.train_csv.resolve(strict=True)
    probe = api.preflight(ROOT, train)
    api.armed(probe, True, args.expected_machine_id)
    started = perf_counter()

    records = json.loads((RUNTIME / "char_svd_references.json").read_bytes())
    records["partition"] = RUNTIME / "time-assignments.npy"
    metrics = evaluate_on_target(train, records)
    result = {**probe, "task": TASK, "elapsed_seconds": perf_counter() - started,
              "runner_sha256": api.sha256(Path(__file__)), "development_metrics": metrics}
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
